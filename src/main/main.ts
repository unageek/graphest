import {
  app,
  BrowserWindow,
  clipboard,
  dialog,
  Menu,
  MenuItem,
  nativeTheme,
  screen,
  shell,
  ipcMain as untypedIpcMain,
} from "electron";
import installExtension, {
  REACT_DEVELOPER_TOOLS,
  REDUX_DEVTOOLS,
} from "electron-devtools-installer";
import { autoUpdater } from "electron-updater";
import _ from "lodash";
import assert from "node:assert";
import {
  ChildProcess,
  execFile,
  ExecFileException,
  spawn,
} from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import url from "node:url";
import util from "node:util";
import { bignum } from "../common/BigNumber";
import { Command } from "../common/command";
import {
  GRAPH_TILE_EXTENSION,
  GRAPH_TILE_SIZE,
  INITIAL_ZOOM_LEVEL,
  LEAFLET_Z_OFFSET,
  PERTURBATION_X,
  PERTURBATION_Y,
} from "../common/constants";
import { Document } from "../common/document";
import {
  ANTI_ALIASING_OPTIONS,
  EXPORT_GRAPH_TILE_SIZE,
  ExportImageProgress,
  MAX_EXPORT_IMAGE_SIZE,
  MAX_EXPORT_TIMEOUT,
} from "../common/exportImage";
import * as ipc from "../common/ipc";
import { SaveTo } from "../common/ipc";
import { tryParseBignum } from "../common/parse";
import { Range } from "../common/range";
import * as result from "../common/result";
import {
  getDefaultRenderingParallelism,
  getMaxRenderingParallelism,
  Settings,
  settingsSchema,
} from "../common/settings";
import { fromBase64Url, toBase64Url } from "./base64Url";
import { createMainMenu, isCommandEnabled, MenuState } from "./mainMenu";
import { deserialize, serialize } from "./serialize";

const fsPromises = fs.promises;

const ipcMain = untypedIpcMain as ipc.IpcMain;

interface TypedWebContents extends Electron.WebContents {
  send<T extends ipc.MessageToRenderer>(
    channel: T["channel"],
    ...args: T["args"]
  ): void;
}

interface BrowserWindowWithTypedWebContents extends Electron.BrowserWindow {
  webContents: TypedWebContents;
}

// The Lifecycle of a Job
//
//                        |  Running graph(1)  |
//                        |                    |
//                        |                    |
//        +----------+    |    +----------+    |    +----------+
//   ●--->|  Queued  +-------->|  Active  +-------->|  Exited  |
//        +----------+    |    +--+----+--+    |    +----------+
//                        |       | Λ  |       |
//                        |       | |  +---------------+
//                       Pause *1 | | Resume *2|       | SIGKILL
//                        |       V |          |       V
//                        |    +----+-----+    |    +----------+
//                        |    | Sleeping +-------->| Aborted  |
//                        |    +----------+  SIG-   +----------+
//                        |                  KILL
//                        |                    |
//
// *1. graph(1) pauses execution right after initialization and every after it finishes
//     writing to the output image.
// *2. graph(1) resumes execution when it receives a newline character from stdin.

/** The maximum amount of memory in MiB that each graph task for exporting images can use. */
const GRAPH_TASK_MEM_LIMIT = 1024;

/** The maximum amount of memory in MiB that each running job can use. */
const JOB_MEM_LIMIT = 64;

const SAMPLE_DOCUMENT_URL =
  "graphest:///eyJjZW50ZXIiOlswLDBdLCJncmFwaHMiOlt7ImNvbG9yIjoicmdiYSgwLCA3OCwgMTQwLCAwLjgpIiwicmVsYXRpb24iOiJ5ID0gc2luKHgpIiwidGhpY2tuZXNzIjoxfV0sInZlcnNpb24iOjEsInpvb21MZXZlbCI6Nn0=";

const URL_PREFIX = "graphest:///";

interface GraphTask {
  args: string[];
}

interface Job {
  aborted: boolean;
  args: string[];
  outFile: string;
  proc?: ChildProcess;
  relId: string;
  tileId: string;
}

type JobFilter = (job: Job) => boolean;

interface Tile {
  id: string;
  url: string;
  version?: number;
}

interface Relation {
  highRes: boolean;
  id: string;
  nextTileNumber: number;
  outDir: string;
  suffixArgs: string[];
  tiles: Map<string, Tile>;
}

function getBundledExecutable(name: string): string {
  // ".exe" is required for pointing to executables inside .asar archives.
  return path.join(
    __dirname,
    process.platform === "win32" ? name + ".exe" : name,
  );
}

let queuedJobs: Job[] = [];
let activeJobs: Job[] = [];
let sleepingJobs: Job[] = [];

// The PID lets `removeStaleOutDirs` tell whether the owner is still running.
const baseOutDir: string = fs.mkdtempSync(
  path.join(os.tmpdir(), `graphest-${process.pid}-`),
);
const composeExec: string = getBundledExecutable("compose");
const concatenateExec: string = getBundledExecutable("concatenate");
let currentPath: string | undefined;
let documentIsOpen = false;
let exportImageAbortController: AbortController | undefined;
const graphExec: string = getBundledExecutable("graph");
let lastSavedDoc: Document = {
  background: "white",
  center: [0, 0],
  foreground: "black",
  graphs: [],
  version: 1,
  zoomLevel: INITIAL_ZOOM_LEVEL,
};
let mainMenu: Menu | undefined;
let mainMenuState: MenuState | undefined;
let mainWindow: BrowserWindowWithTypedWebContents | undefined;
let nextExportImageId = 0;
let nextRelId = 0;
const pendingWarnings: string[] = [];
let postStartup: (() => void | Promise<void>) | undefined = async () => {
  const arg = getDocumentArg(process.argv);
  if (arg !== undefined) {
    await openFileOrUrl(arg);
  }
};
let postUnload: (() => void | Promise<void>) | undefined;
const relationById = new Map<string, Relation>();
const relKeyToRelId = new Map<string, string>();
let rendererIsReady = false;
let settings: Settings = loadSettings();
let settingsWindow: BrowserWindow | undefined;
let viewOptions: ipc.ViewOptions = {
  highRes: false,
  showAxes: true,
  showMajorGrid: true,
  showMinorGrid: true,
};

function createMainWindow() {
  const width = 1200;
  const height = 800;
  mainWindow = new BrowserWindow({
    height,
    minHeight: 300,
    minWidth: 300,
    // `titleBarOverlay` exposes the title bar area to CSS as `env(titlebar-area-*)`,
    // and on Windows and Linux, makes Electron draw the window buttons with the given colors.
    titleBarOverlay:
      process.platform === "darwin" ? true : getTitleBarOverlay(),
    titleBarStyle: "hidden",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      spellcheck: false,
    },
    width,
    ...getCenteredPosition(width, height),
  })
    .on("close", (e) => {
      if (documentIsOpen) {
        postUnload = () => mainWindow?.close();
        mainWindow?.webContents.send<ipc.InitiateUnload>(ipc.initiateUnload);
        e.preventDefault();
      }
    })
    .on("closed", () => {
      mainWindow = undefined;
      rendererIsReady = false;
      updateMainMenu();
      if (settingsWindow && !settingsWindow.isDestroyed()) {
        settingsWindow.close();
      }
    })
    .on("enter-full-screen", () => {
      // macOS can activate another app (e.g., Finder) on entering full screen,
      // which prevents the menu bar from being revealed by hovering.
      if (process.platform === "darwin") {
        app.focus({ steal: true });
      }
    });
  mainWindow.loadFile(path.join(__dirname, "index.html"));

  if (process.platform !== "darwin") {
    nativeTheme.on("updated", () => {
      mainWindow?.setTitleBarOverlay(getTitleBarOverlay());
    });
  }
}

function createSettingsWindow() {
  const width = 320;
  const height = 240;
  settingsWindow = new BrowserWindow({
    // On Windows and Linux, Electron sets the application menu on a new window,
    // and `removeMenu` removes the menu again. With `useContentSize`, each change resizes
    // the window unless the menu bar is hidden automatically.
    autoHideMenuBar: true,
    fullscreenable: false,
    height,
    maximizable: false,
    minimizable: false,
    // On macOS, settings windows are independent of document windows.
    parent: process.platform === "darwin" ? undefined : mainWindow,
    resizable: false,
    useContentSize: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      spellcheck: false,
    },
    width,
    ...getCenteredPosition(width, height),
  }).on("closed", () => {
    settingsWindow = undefined;
  });
  settingsWindow.removeMenu();
  settingsWindow.loadFile(path.join(__dirname, "settings.html"));
}

function resetBrowserZoom() {
  // Another possible solution:
  //   https://github.com/electron/electron/issues/10572#issuecomment-944822575

  try {
    const prefsFile = path.join(app.getPath("userData"), "Preferences");
    const prefs = JSON.parse(fs.readFileSync(prefsFile, "utf8"));
    delete prefs.partition;
    fs.writeFileSync(prefsFile, JSON.stringify(prefs));
  } catch {
    // ignore
  }
}

// https://www.electronjs.org/docs/latest/tutorial/launch-app-from-url-in-another-app
if (process.defaultApp) {
  const [appPath] = getPositionalArgs(process.argv);
  if (appPath !== undefined) {
    app.setAsDefaultProtocolClient("graphest", process.execPath, [
      path.resolve(appPath),
    ]);
  }
} else {
  app.setAsDefaultProtocolClient("graphest");
}

if (process.platform === "linux") {
  // Keep the menu out of the global menu bar of the desktop, as the renderer shows it in the title bar.
  process.env.ELECTRON_FORCE_WINDOW_MENU_BAR = "1";
}

app.whenReady().then(async () => {
  resetBrowserZoom();
  updateMainMenu();

  if (!app.isPackaged) {
    try {
      // https://github.com/MarshallOfSound/electron-devtools-installer/issues/195#issuecomment-932634933
      await installExtension([REACT_DEVELOPER_TOOLS, REDUX_DEVTOOLS], {
        loadExtensionOptions: { allowFileAccess: true },
      });
    } catch {
      // Maybe no internet connection.
    }
  }

  createMainWindow();
  autoUpdater.checkForUpdatesAndNotify();
  removeStaleOutDirs();
});

app.on("open-file", (e, path) => {
  e.preventDefault();
  openFile(path);
});

app.on("open-url", (_, url) => {
  openUrl(url);
});

app.on("quit", () => {
  abortJobs();
  exportImageAbortController?.abort();
  try {
    fs.rmSync(baseOutDir, { force: true, recursive: true });
  } catch {
    // Left for `removeStaleOutDirs` of the next launch.
  }
});

app.on("window-all-closed", () => {
  app.quit();
});

ipcMain.handle<ipc.AbortExportImage>(ipc.abortExportImage, async () => {
  exportImageAbortController?.abort();
});

ipcMain.handle<ipc.AbortGraphing>(
  ipc.abortGraphing,
  async (_, relId, tileId) => {
    abortJobs(
      (j) => j.relId === relId && (tileId === undefined || j.tileId === tileId),
    );
  },
);

ipcMain.handle<ipc.ClickMainMenuItem>(
  ipc.clickMainMenuItem,
  async (_, path) => {
    let menu = mainMenu;
    let item: MenuItem | undefined;
    for (const index of path) {
      item = menu?.items[index];
      menu = item?.submenu;
    }
    if (item && mainWindow) {
      item.click(undefined, mainWindow, mainWindow.webContents);
    }
  },
);

ipcMain.handle<ipc.ExportImage>(ipc.exportImage, async (__, data, opts) => {
  if (data.graphs.length === 0) {
    return;
  }

  const outDir = path.join(baseOutDir, "export");
  if (!fs.existsSync(outDir)) {
    await fsPromises.mkdir(outDir);
  }

  const bounds = [opts.xMin, opts.xMax, opts.yMin, opts.yMax].map(
    (x) => tryParseBignum(x).ok,
  );

  if (!(
    bounds.every((x) => x !== undefined) &&
    bounds[0].lt(bounds[1]) &&
    bounds[2].lt(bounds[3]) &&
    ANTI_ALIASING_OPTIONS.includes(opts.antiAliasing) &&
    Number.isInteger(opts.height) &&
    opts.height > 0 &&
    opts.height <= MAX_EXPORT_IMAGE_SIZE &&
    path &&
    Number.isInteger(opts.timeout) &&
    opts.timeout > 0 &&
    opts.timeout <= MAX_EXPORT_TIMEOUT &&
    Number.isInteger(opts.width) &&
    opts.width > 0 &&
    opts.width <= MAX_EXPORT_IMAGE_SIZE
  )) {
    return;
  }

  const entries = [];
  for (const graph of data.graphs) {
    const rel = relationById.get(graph.relId);
    if (rel === undefined) {
      return;
    }

    entries.push({
      path: path.join(outDir, nextExportImageId.toString() + ".png"),
      rel,
      tilePathPrefix: path.join(outDir, nextExportImageId.toString() + "-"),
      tilePathSuffix: ".png",
      ...graph,
    });
    nextExportImageId++;
  }

  const abortController = new AbortController();
  exportImageAbortController = abortController;

  function runGraphTasks(tasks: GraphTask[]) {
    return new Promise((resolve, reject) => {
      const messages = new Set<string>();
      const maxProcesses =
        settings.renderingParallelism ??
        getDefaultRenderingParallelism(getSystemInformation());
      const totalTasks = tasks.length;
      let completedTasks = 0;

      notifyExportImageStatusChanged({
        messages: [...messages],
        numTiles: totalTasks,
        numTilesRendered: completedTasks,
      });

      async function run() {
        const task = tasks.shift();
        if (task === undefined) {
          return;
        }

        try {
          const { stderr } = await util.promisify(execFile)(
            graphExec,
            task.args,
            { signal: abortController.signal },
          );
          completedTasks++;

          if (stderr) {
            messages.add(stderr.trimEnd());
          }
          notifyExportImageStatusChanged({
            messages: [...messages],
            numTiles: totalTasks,
            numTilesRendered: completedTasks,
          });

          if (completedTasks === totalTasks) {
            resolve(null);
          } else {
            run();
          }
        } catch (e) {
          const { stderr } = e as ExecFileException;
          if (typeof stderr === "string" && stderr) {
            console.warn(stderr.trimEnd());
          }
          console.error("`graph` failed:", `'${task.args.join("' '")}'`);
          abortController.abort();
          reject();
        }
      }

      for (let i = 0; i < maxProcesses; i++) {
        run();
      }
    });
  }

  const xTiles = Math.ceil(
    (opts.antiAliasing * opts.width) / EXPORT_GRAPH_TILE_SIZE,
  );
  const yTiles = Math.ceil(
    (opts.antiAliasing * opts.height) / EXPORT_GRAPH_TILE_SIZE,
  );
  const tileWidth = opts.width / xTiles;
  const tileHeight = opts.height / yTiles;

  const pixelWidth = bounds[1].minus(bounds[0]).div(opts.width);
  const pixelHeight = bounds[3].minus(bounds[2]).div(opts.height);
  const x0 = bounds[0].minus(pixelWidth.times(PERTURBATION_X));
  const y1 = bounds[3].minus(pixelHeight.times(PERTURBATION_Y));

  let graphTasks: GraphTask[] = [];
  for (let k = 0; k < entries.length; k++) {
    const entry = entries[k];

    for (let iTile = 0; iTile < yTiles; iTile++) {
      const i0 = Math.round(iTile * tileHeight);
      const i1 = Math.round((iTile + 1) * tileHeight);
      const height = i1 - i0;
      for (let jTile = 0; jTile < xTiles; jTile++) {
        const j0 = Math.round(jTile * tileWidth);
        const j1 = Math.round((jTile + 1) * tileWidth);
        const width = j1 - j0;

        const bounds = [
          x0.plus(pixelWidth.times(j0)),
          x0.plus(pixelWidth.times(j1)),
          y1.minus(pixelHeight.times(i1)),
          y1.minus(pixelHeight.times(i0)),
        ];

        const path = `${entry.tilePathPrefix}${k}-${iTile}-${jTile}${entry.tilePathSuffix}`;
        const args = [
          "--bounds",
          ...bounds.map((b) => b.toString()),
          "--gray-alpha",
          "--mem-limit",
          GRAPH_TASK_MEM_LIMIT.toString(),
          "--output",
          path,
          "--output-once",
          "--pen-size",
          entry.thickness.toString(),
          "--size",
          width.toString(),
          height.toString(),
          "--ssaa",
          opts.antiAliasing.toString(),
          "--timeout",
          (1000 * opts.timeout).toString(),
          ...entry.rel.suffixArgs,
        ];
        graphTasks.push({ args });
      }
    }
  }

  // Try to make the progress uniform.
  graphTasks = _.shuffle(graphTasks);

  try {
    await runGraphTasks(graphTasks);
  } catch {
    return;
  }

  for (let k = 0; k < entries.length; k++) {
    const entry = entries[k];

    const args = [
      "--output",
      entry.path,
      "--prefix",
      `${entry.tilePathPrefix}${k}-`,
      "--size",
      opts.width.toString(),
      opts.height.toString(),
      "--suffix",
      entry.tilePathSuffix,
      "--x-tiles",
      xTiles.toString(),
      "--y-tiles",
      yTiles.toString(),
    ];
    try {
      const { stderr } = await util.promisify(execFile)(concatenateExec, args, {
        signal: abortController.signal,
      });
      if (stderr) {
        console.warn(stderr.trimEnd());
      }
    } catch (e) {
      const { stderr } = e as ExecFileException;
      if (typeof stderr === "string" && stderr) {
        console.warn(stderr.trimEnd());
      }
      console.error("`concatenate` failed:", `'${args.join("' '")}'`);
      return;
    }
  }

  const args = [
    ...entries.flatMap((entry) => ["--add", entry.path, entry.color]),
    "--background",
    opts.transparent ? "#00000000" : data.background,
    ...(opts.correctAlpha ? ["--correct-alpha"] : []),
    "--output",
    opts.path,
  ];
  try {
    const { stderr } = await util.promisify(execFile)(composeExec, args, {
      signal: abortController.signal,
    });
    if (stderr) {
      console.warn(stderr.trimEnd());
    }
  } catch (e) {
    const { stderr } = e as ExecFileException;
    if (typeof stderr === "string" && stderr) {
      console.warn(stderr.trimEnd());
    }
    console.error("`compose` failed:", `'${args.join("' '")}'`);
    return;
  }

  await shell.openPath(opts.path);
});

ipcMain.handle<ipc.GetDefaultExportImagePath>(
  ipc.getDefaultExportImagePath,
  async () => {
    try {
      return path.join(app.getPath("pictures"), "graph.png");
    } catch {
      return "";
    }
  },
);

ipcMain.handle<ipc.GetMainMenu>(ipc.getMainMenu, async () => {
  return mainMenu ? serializeMenu(mainMenu) : [];
});

ipcMain.handle<ipc.GetSettings>(ipc.getSettings, async () => {
  return settings;
});

ipcMain.handle<ipc.GetSystemInformation>(ipc.getSystemInformation, async () => {
  return getSystemInformation();
});

ipcMain.handle<ipc.Ready>(ipc.ready, async () => {
  rendererIsReady = true;
  updateMainMenu();
  const f = postStartup;
  postStartup = undefined;
  await f?.();
  if (!documentIsOpen) {
    openUrl(SAMPLE_DOCUMENT_URL);
  }
  for (const message of pendingWarnings.splice(0)) {
    showWarning(message);
  }
});

ipcMain.handle<ipc.RequestRelation>(
  ipc.requestRelation,
  async (_, rel, graphId, highRes) => {
    try {
      let suffixArgs = [];
      // https://docs.microsoft.com/en-us/troubleshoot/windows-client/shell-experience/command-line-string-limitation
      if (rel.length > 5000) {
        const relationFile = path.join(baseOutDir, nextRelId.toString() + ".i");
        await fsPromises.writeFile(relationFile, rel);
        suffixArgs = ["--input", relationFile];
      } else {
        suffixArgs = ["--", rel];
      }
      const args = ["--dump-ast", "--parse", ...suffixArgs];
      const { stdout } = await util.promisify(execFile)(graphExec, args, {
        maxBuffer: 1024 * 1024 * 1024,
      });
      const ast = stdout.split("\n")[0];
      const relKey = graphId + ":" + highRes.toString() + ":" + ast;
      let relId = relKeyToRelId.get(relKey);
      if (relId === undefined) {
        relId = nextRelId.toString();
        nextRelId++;
        const outDir = path.join(baseOutDir, relId);
        await fsPromises.mkdir(outDir);
        relationById.set(relId, {
          highRes,
          id: relId,
          nextTileNumber: 0,
          outDir,
          suffixArgs,
          tiles: new Map(),
        });
        relKeyToRelId.set(relKey, relId);
      }
      return result.ok(relId);
    } catch (e) {
      const { stderr } = e as ExecFileException;
      if (typeof stderr === "string") {
        const lines = stderr.split("\n");
        const start =
          parseInt((lines[1].match(/^.*:\d+:(\d+)/) as RegExpMatchArray)[1]) -
          1;
        const len = (lines[3].match(/~*$/) as RegExpMatchArray)[0].length;
        const message = (lines[1].match(/error: (.*)$/) as RegExpMatchArray)[1];
        return result.err({
          range: new Range(start, start + len),
          message,
        });
      } else {
        return result.err({
          range: new Range(0, 0),
          message: "unexpected error",
        });
      }
    }
  },
);

ipcMain.handle<ipc.RequestSave>(ipc.requestSave, async (_, doc, to) => {
  save(doc, to);
});

ipcMain.handle<ipc.RequestTile>(
  ipc.requestTile,
  async (_, relId, tileId, coords) => {
    const rel = relationById.get(relId);
    if (rel === undefined) {
      return;
    }

    const tile = rel.tiles.get(tileId);
    const retinaScale = rel.highRes ? 2 : 1;
    if (tile === undefined) {
      // We offset the graph by 0.5px to place the origin at the center of a pixel.
      // The direction of offsetting must be coherent with the configuration of `GridLayer`.
      // We also add asymmetric perturbation to the offset so that
      // points with simple coordinates may not be located on pixel boundaries,
      // which could make lines such as `x y = 0` or `(x + y)(x − y) = 0` look thicker.
      const pixelOffsetX = bignum(
        (0.5 + PERTURBATION_X) / (retinaScale * GRAPH_TILE_SIZE),
      );
      const pixelOffsetY = bignum(
        (0.5 + PERTURBATION_Y) / (retinaScale * GRAPH_TILE_SIZE),
      );
      const widthPerTile = bignum(
        GRAPH_TILE_SIZE * 2 ** (LEAFLET_Z_OFFSET - coords.z),
      );
      const x0 = widthPerTile.times(bignum(coords.x).minus(pixelOffsetX));
      const x1 = widthPerTile.times(bignum(coords.x + 1).minus(pixelOffsetX));
      const y0 = widthPerTile.times(bignum(-coords.y - 1).plus(pixelOffsetY));
      const y1 = widthPerTile.times(bignum(-coords.y).plus(pixelOffsetY));

      const outFile = path.join(rel.outDir, rel.nextTileNumber + ".png");
      rel.nextTileNumber++;

      const newTile: Tile = {
        id: tileId,
        url: url.pathToFileURL(outFile).href,
      };
      rel.tiles.set(tileId, newTile);

      const job: Job = {
        aborted: false,
        args: [
          "--bounds",
          x0.toString(),
          x1.toString(),
          y0.toString(),
          y1.toString(),
          "--size",
          (retinaScale * GRAPH_TILE_SIZE).toString(),
          (retinaScale * GRAPH_TILE_SIZE).toString(),
          "--pad-right",
          (retinaScale * GRAPH_TILE_EXTENSION).toString(),
          "--pad-bottom",
          (retinaScale * GRAPH_TILE_EXTENSION).toString(),
          "--dilate",
          retinaScale === 2 ? "0,0,0;0,1,1;0,1,1" : "1",
          "--gray-alpha",
          "--output",
          outFile,
          "--mem-limit",
          JOB_MEM_LIMIT.toString(),
          "--pause-per-iteration",
          ...rel.suffixArgs,
        ],
        outFile,
        relId,
        tileId,
      };
      pushJob(job);
      updateQueue();
    } else {
      if (tile.version !== undefined) {
        notifyTileReady(relId, tileId, false);
      }
    }
  },
);

ipcMain.handle<ipc.RequestUnload>(ipc.requestUnload, async (_, doc) => {
  unload(doc);
});

ipcMain.handle<ipc.SetSettings>(ipc.setSettings, async (_, newSettings) => {
  settings = normalizeSettings(newSettings);
  saveSettings();
  updateQueue();
});

ipcMain.handle<ipc.ShowSaveDialog>(ipc.showSaveDialog, async (_, path) => {
  if (!mainWindow) return undefined;
  const result = await dialog.showSaveDialog(mainWindow, {
    defaultPath: path,
    filters: [{ name: "PNG", extensions: ["png"] }],
  });
  return result.filePath;
});

ipcMain.handle<ipc.ViewOptionsChanged>(
  ipc.viewOptionsChanged,
  async (_, options) => {
    viewOptions = options;
    updateMainMenu();
  },
);

function abortJobs(filter: JobFilter = () => true) {
  const jobsToAbort = queuedJobs
    .concat(activeJobs, sleepingJobs)
    .filter(filter);
  for (const job of jobsToAbort) {
    const proc = job.proc;
    if (proc !== undefined && proc.exitCode === null) {
      proc.kill("SIGKILL");
    }
    job.aborted = true;
    relationById.get(job.relId)?.tiles.delete(job.tileId);
    popJob(job);
  }
  updateQueue();
}

function checkAndNotifyGraphingStatusChanged(relId: string) {
  updateMainMenu();

  const nRelJobs = countJobs((j) => j.relId === relId);
  if (nRelJobs === 1) {
    notifyGraphingStatusChanged(relId, true);
  } else if (nRelJobs === 0) {
    notifyGraphingStatusChanged(relId, false);
  }
}

function countJobs(filter: JobFilter = () => true): number {
  return (
    queuedJobs.filter(filter).length +
    activeJobs.filter(filter).length +
    sleepingJobs.filter(filter).length
  );
}

function defaultSavePath(): string {
  try {
    return path.join(app.getPath("documents"), "Untitled.graphest");
  } catch {
    return "";
  }
}

function deprioritize(job: Job) {
  if (activeJobs.length <= getMaxActiveJobs() && sleepingJobs.length === 0) {
    job.proc?.stdin?.write("\n");
    return;
  }

  const nBefore = countJobs();
  activeJobs = activeJobs.filter((j) => j !== job);
  sleepingJobs = sleepingJobs.filter((j) => j !== job);
  sleepingJobs.push(job);
  const nAfter = countJobs();
  assert(nBefore === nAfter);

  updateQueue();
}

/**
 * Returns the position of a window of the given size centered in the work area of the primary display.
 *
 * Passing the position to the constructor works around the issue where the window is not centered
 * on macOS.
 */
function getCenteredPosition(
  width: number,
  height: number,
): { x: number; y: number } {
  const { workArea } = screen.getPrimaryDisplay();
  return {
    x: Math.floor(workArea.x + Math.max(0, (workArea.width - width) / 2)),
    y: Math.floor(workArea.y + Math.max(0, (workArea.height - height) / 2)),
  };
}

function getCurrentFilenameForDisplay(): string {
  return getFilenameForDisplay(currentPath);
}

function getDocumentArg(argv: string[]): string | undefined {
  // In development, the first one is the app path.
  return getPositionalArgs(argv)[process.defaultApp ? 1 : 0];
}

function getFilenameForDisplay(thePath?: string): string {
  if (thePath !== undefined) {
    return path.basename(thePath, ".graphest");
  } else {
    return "Untitled";
  }
}

/** Returns the maximum number of active jobs. */
function getMaxActiveJobs(): number {
  return settings.cpuLimit;
}

/** Returns the maximum number of running (both active and sleeping) jobs. */
function getMaxJobs(): number {
  return (settings.memoryLimit * 1024) / JOB_MEM_LIMIT;
}

function getMenuState(): MenuState {
  return { graphing: countJobs() > 0, rendererIsReady, viewOptions };
}

// Chromium and Electron leave their switches in `process.argv`.
function getPositionalArgs(argv: string[]): string[] {
  return argv.slice(1).filter((arg) => !arg.startsWith("-"));
}

function getSettingsFile(): string {
  return path.join(app.getPath("userData"), "settings.json");
}

function getSystemInformation(): ipc.SystemInformation {
  return {
    logicalCores: os.availableParallelism(),
    memory: Math.floor(os.totalmem() / 2 ** 30),
  };
}

function getTitleBarOverlay(): Electron.TitleBarOverlay {
  return {
    color: "#00000000",
    // Same as the title bar on macOS.
    height: 32,
    // Fluent UI's `colorNeutralForeground1`.
    symbolColor: nativeTheme.shouldUseDarkColors ? "#ffffff" : "#242424",
  };
}

function invokeCommand(command: Command) {
  if (!isCommandEnabled(command, getMenuState())) {
    // On macOS, a native menu item is enabled until its menu is shown for the first time,
    // so the accelerator of a disabled item can activate the item.
    // Rebuilding the menu restores the checked state that Electron has toggled.
    mainMenuState = undefined;
    updateMainMenu();
    return;
  }

  switch (command) {
    case Command.AbortGraphing:
      abortJobs();
      break;

    case Command.HighResolution:
    case Command.ShowAxes:
    case Command.ShowMajorGrid:
    case Command.ShowMinorGrid:
      mainWindow?.webContents.send<ipc.CommandInvoked>(
        ipc.commandInvoked,
        command,
      );
      break;

    case Command.NewDocument:
      newDocument();
      break;

    case Command.Open:
      open();
      break;

    case Command.OpenFromClipboard:
      openFromClipboard();
      break;

    case Command.Save:
      mainWindow?.webContents.send<ipc.InitiateSave>(
        ipc.initiateSave,
        SaveTo.CurrentFile,
      );
      break;

    case Command.SaveAs:
      mainWindow?.webContents.send<ipc.InitiateSave>(
        ipc.initiateSave,
        SaveTo.NewFile,
      );
      break;

    case Command.SaveToClipboard:
      mainWindow?.webContents.send<ipc.InitiateSave>(
        ipc.initiateSave,
        SaveTo.Clipboard,
      );
      break;

    case Command.Settings:
      showSettingsWindow();
      break;
  }
}

function loadDocument(doc: Document, path?: string) {
  if (!mainWindow) return;

  currentPath = path;
  documentIsOpen = true;
  lastSavedDoc = doc;
  mainWindow.setRepresentedFilename(path ?? "");
  updateTitle();
  mainWindow.webContents.send<ipc.Load>(ipc.load, doc);
}

function loadSettings(): Settings {
  try {
    const data = fs.readFileSync(getSettingsFile(), "utf8");
    return normalizeSettings(JSON.parse(data));
  } catch {
    return normalizeSettings({});
  }
}

function newDocument() {
  openUrl(
    "graphest:///eyJncmFwaHMiOlt7ImNvbG9yIjoicmdiYSgwLCA3OCwgMTQwLCAwLjgpIiwicmVsYXRpb24iOiIiLCJ0aGlja25lc3MiOjF9XSwidmVyc2lvbiI6MX0=",
  );
}

function normalizeSettings(data: unknown): Settings {
  const parsed = settingsSchema.parse(data);
  const info = getSystemInformation();
  return {
    ...parsed,
    cpuLimit: Math.min(parsed.cpuLimit, info.logicalCores),
    memoryLimit: Math.min(parsed.memoryLimit, info.memory),
    renderingParallelism:
      parsed.renderingParallelism &&
      Math.min(parsed.renderingParallelism, getMaxRenderingParallelism(info)),
  };
}

function notifyExportImageStatusChanged(progress: ExportImageProgress) {
  mainWindow?.webContents.send<ipc.ExportImageStatusChanged>(
    ipc.exportImageStatusChanged,
    progress,
  );
}

function notifyGraphingStatusChanged(relId: string, processing: boolean) {
  mainWindow?.webContents.send<ipc.GraphingStatusChanged>(
    ipc.graphingStatusChanged,
    relId,
    processing,
  );
}

function notifyTileReady(
  relId: string,
  tileId: string,
  incrementVersion: boolean,
) {
  const tile = relationById.get(relId)?.tiles.get(tileId);
  if (tile === undefined) {
    return;
  }

  if (incrementVersion) {
    tile.version = (tile.version ?? 0) + 1;
  }

  mainWindow?.webContents.send<ipc.TileReady>(
    ipc.tileReady,
    relId,
    tileId,
    tile.url + "?v=" + tile.version,
  );
}

async function open() {
  if (!mainWindow) return;

  const result = await dialog.showOpenDialog(mainWindow, {
    defaultPath: currentPath ?? defaultSavePath(),
    filters: [{ name: "Graphest Document", extensions: ["graphest"] }],
  });
  if (result.filePaths.length !== 1) return;
  const path = result.filePaths[0];

  openFile(path);
}

async function openFile(path: string) {
  let doc: Document;
  try {
    const data = await fsPromises.readFile(path, { encoding: "utf8" });
    doc = deserialize(data);
  } catch (e) {
    console.log("open failed", e);
    showOpenFailedWarning(path);
    return;
  }

  if (!mainWindow || !rendererIsReady) {
    postStartup = () => loadDocument(doc, path);
    return;
  }

  if (documentIsOpen) {
    // Unloading can save the current document to `path`, so read it again afterwards.
    postUnload = () => openFile(path);
    mainWindow.webContents.send<ipc.InitiateUnload>(ipc.initiateUnload);
    return;
  }

  loadDocument(doc, path);
}

async function openFileOrUrl(s: string) {
  if (s.startsWith(URL_PREFIX)) {
    openUrl(s);
    return;
  }

  let filePath: string;
  try {
    filePath = s.startsWith("file:") ? url.fileURLToPath(s) : path.resolve(s);
  } catch (e) {
    console.log("open failed", e);
    showOpenFailedWarning(s);
    return;
  }

  await openFile(filePath);
}

async function openFromClipboard() {
  openUrl(await clipboard.readText());
}

function openUrl(url: string) {
  if (!url.startsWith(URL_PREFIX)) return;

  let doc: Document;
  try {
    const data = fromBase64Url(url.substring(URL_PREFIX.length));
    doc = deserialize(data);
  } catch (e) {
    console.log("open failed", e);
    showWarning("The link could not be opened.");
    return;
  }

  if (!mainWindow || !rendererIsReady) {
    postStartup = () => loadDocument(doc);
    return;
  }

  if (documentIsOpen) {
    postUnload = () => openUrl(url);
    mainWindow.webContents.send<ipc.InitiateUnload>(ipc.initiateUnload);
    return;
  }

  loadDocument(doc);
}

function popJob(job: Job) {
  const nBefore = countJobs();
  queuedJobs = queuedJobs.filter((j) => j !== job);
  activeJobs = activeJobs.filter((j) => j !== job);
  sleepingJobs = sleepingJobs.filter((j) => j !== job);
  const nAfter = countJobs();
  assert(nBefore === nAfter + 1);
}

function processExists(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    // Only ESRCH means that no such process exists.
    return !(e instanceof Error && "code" in e && e.code === "ESRCH");
  }
}

function pushJob(job: Job) {
  queuedJobs.push(job);
}

/** Removes the temporary directories of instances that did not quit normally. */
async function removeStaleOutDirs() {
  const tmpDir = os.tmpdir();
  let names: string[];
  try {
    names = await fsPromises.readdir(tmpDir);
  } catch {
    return;
  }

  for (const name of names) {
    const match = name.match(/^graphest-(\d+)-[0-9A-Za-z]{6}$/);
    if (!match || name === path.basename(baseOutDir)) continue;

    const pid = Number(match[1]);
    if (pid !== process.pid && processExists(pid)) continue;

    const dir = path.join(tmpDir, name);
    try {
      const stats = await fsPromises.lstat(dir);
      // Skip anything but directories owned by the current user. On Linux,
      // another user can create a directory with a matching name in the
      // shared /tmp and make it writable by everyone. While `fs.rm` walks
      // through it, they can swap one of its subdirectories for a symlink to
      // one of the current user's directories, such as ~/Documents, and
      // `fs.rm` then deletes the files there.
      if (
        !stats.isDirectory() ||
        (process.getuid !== undefined && stats.uid !== process.getuid())
      ) {
        continue;
      }

      await fsPromises.rm(dir, { force: true, recursive: true });
    } catch {
      // Retried at the next launch.
    }
  }
}

async function save(doc: Document, to: SaveTo): Promise<boolean> {
  if (!mainWindow) return false;

  const data = serialize(doc);

  if (to === SaveTo.Clipboard) {
    await clipboard.writeText(URL_PREFIX + toBase64Url(data));
    return true;
  }

  let path = currentPath;
  if (to === SaveTo.NewFile || path === undefined) {
    const result = await dialog.showSaveDialog(mainWindow, {
      defaultPath: path ?? defaultSavePath(),
      filters: [{ name: "Graphest Document", extensions: ["graphest"] }],
    });
    if (!result.filePath) return false;
    path = result.filePath;
  }

  try {
    await fsPromises.writeFile(path, data);
    if (process.platform === "darwin") {
      // Hide filename extension.
      await spawn("SetFile", ["-a", "E", path]);
    }
    currentPath = path;
    lastSavedDoc = doc;
    mainWindow.setRepresentedFilename(path);
    updateTitle();
    return true;
  } catch (e) {
    console.log("save failed", e);
    await dialog.showMessageBox({
      type: "warning",
      message:
        `The document “${getCurrentFilenameForDisplay()}” could not be saved` +
        (to === SaveTo.CurrentFile
          ? "."
          : ` as “${getFilenameForDisplay(path)}”.`),
    });
    return false;
  }
}

function saveSettings() {
  try {
    fs.writeFileSync(getSettingsFile(), JSON.stringify(settings, null, 2));
  } catch (e) {
    console.log("saving settings failed", e);
  }
}

function serializeMenu(menu: Menu): ipc.MenuItemData[] {
  return menu.items.map((item) => ({
    accelerator: item.accelerator ?? undefined,
    checked: item.checked,
    enabled: item.enabled,
    label: item.label,
    submenu: item.submenu && serializeMenu(item.submenu),
    type: item.type,
    visible: item.visible,
  }));
}

function showOpenFailedWarning(path: string) {
  showWarning(
    `The document “${getFilenameForDisplay(path)}”` + " could not be opened.",
  );
}

function showSettingsWindow() {
  if (settingsWindow) {
    settingsWindow.focus();
  } else {
    createSettingsWindow();
  }
}

function showWarning(message: string) {
  if (!mainWindow || !rendererIsReady) {
    pendingWarnings.push(message);
    return;
  }

  dialog.showMessageBox(mainWindow, { message, type: "warning" });
}

async function unload(doc: Document) {
  if (_.isEqual(doc, lastSavedDoc)) {
    documentIsOpen = false;
    postUnload?.();
    postUnload = undefined;
    return;
  }

  const result = await dialog.showMessageBox({
    message: `Do you want to save the changes made to the document “${getCurrentFilenameForDisplay()}”?`,
    detail: "Your changes will be lost if you don't save them.",
    buttons: ["Save…", "Don't Save", "Cancel"],
    noLink: true,
  });
  if (
    (result.response === 0 && (await save(doc, SaveTo.CurrentFile))) ||
    result.response === 1
  ) {
    documentIsOpen = false;
    postUnload?.();
    postUnload = undefined;
  }
}

/**
 * Rebuilds the main menu if the menu state has changed.
 *
 * Menu items are never updated in place, as Electron applies a change of a menu item
 * to the native menu item only when the menu is shown.
 */
function updateMainMenu() {
  const state = getMenuState();
  if (_.isEqual(state, mainMenuState)) return;

  mainMenuState = state;
  mainMenu = createMainMenu(state, invokeCommand);
  Menu.setApplicationMenu(mainMenu);

  // On Windows and Linux, setting the application menu sets the menu of every window.
  settingsWindow?.removeMenu();
}

function updateQueue() {
  while (activeJobs.length < getMaxActiveJobs() && sleepingJobs.length > 0) {
    const job = sleepingJobs.shift();
    if (job !== undefined) {
      activeJobs.push(job);
      job.proc?.stdin?.write("\n");
    }
  }

  while (
    activeJobs.length + sleepingJobs.length < getMaxJobs() &&
    queuedJobs.length > 0
  ) {
    const job = queuedJobs.shift();
    if (job !== undefined) {
      // Don't do `await fsPromises.open(...)` here,
      // which can break the order of execution of `requestTile`/`abortGraphing`.
      fs.closeSync(fs.openSync(job.outFile, "w"));

      const onFileChange = () => {
        if (!job.aborted) {
          deprioritize(job);
          notifyTileReady(job.relId, job.tileId, true);
        }
      };

      let watcher: fs.FSWatcher | undefined;
      try {
        watcher = fs.watch(job.outFile, { persistent: false });
        watcher.on("change", onFileChange);
      } catch {
        // It is likely that the file has been deleted.
      }

      job.proc = execFile(graphExec, job.args);
      job.proc.once("exit", () => {
        job.proc = undefined;
        watcher?.off("change", onFileChange);
        watcher?.close();
        if (!job.aborted) {
          popJob(job);
          updateQueue();
          // This is required because neither the file stat may not have been updated
          // nor `watcher` may not have fired the 'change' event at this moment (why?).
          notifyTileReady(job.relId, job.tileId, true);
        }
        checkAndNotifyGraphingStatusChanged(job.relId);
      });
      job.proc.stdin?.on("error", () => {
        // ignore
      });

      const nBefore = countJobs();
      if (activeJobs.length < getMaxActiveJobs()) {
        activeJobs.push(job);
        job.proc.stdin?.write("\n");
      } else {
        sleepingJobs.unshift(job);
      }
      const nAfter = countJobs();
      assert(nAfter === nBefore + 1);

      checkAndNotifyGraphingStatusChanged(job.relId);
    }
  }
}

function updateTitle() {
  const title = getCurrentFilenameForDisplay();
  mainWindow?.setTitle(title);
  mainWindow?.webContents.send<ipc.TitleChanged>(ipc.titleChanged, title);
}
