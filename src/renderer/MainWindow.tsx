import { FluentProvider, tokens } from "@fluentui/react-components";
import "@fontsource/noto-sans/400.css";
import Color from "color";
import { isEqual } from "lodash";
import { StrictMode, useCallback, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import { Provider, useDispatch } from "react-redux";
import { Command } from "../common/command";
import { Document } from "../common/document";
import { ExportImageGraph, ExportImageOptions } from "../common/exportImage";
import * as ipc from "../common/ipc";
import { RequestRelationResult } from "../common/ipc";
import "./App.css";
import { ColorsDialog } from "./ColorsDialog";
import { CommandBar } from "./CommandBar";
import { GoToDialog } from "./GoToDialog";
import { GraphBars } from "./GraphBars";
import { GraphView } from "./GraphView";
import {
  addGraph,
  addProcessingRelId,
  removeAllGraphs,
  removeProcessingRelId,
  setCenter,
  setExportImageProgress,
  setGraphBackground,
  setGraphForeground,
  setHighRes,
  setLastExportImageOpts,
  setResetView,
  setShowAxes,
  setShowColorsDialog,
  setShowExportImageDialog,
  setShowGoToDialog,
  setShowMajorGrid,
  setShowMinorGrid,
  setTitle,
  setZoomLevel,
  useSelector,
} from "./models/app";
import { setGraphRelation } from "./models/graph";
import { store } from "./models/store";
import { RenderDialog } from "./RenderDialog";
import { frostedGlass, frostedGlassVariables, useSystemTheme } from "./styles";
import { TitleBar } from "./TitleBar";

const abortExportImage = async () => {
  await window.ipcRenderer.invoke<ipc.AbortExportImage>(ipc.abortExportImage);
};

const exportImage = async (opts: ExportImageOptions) => {
  const state = store.getState();
  const graphs: ExportImageGraph[] = [];

  for (const graphId of state.graphs.allIds) {
    const graph = state.graphs.byId[graphId];
    const { color, relId, show, thickness } = graph;
    if (!relId || !show) {
      continue;
    }
    graphs.push({ color: new Color(color).hexa(), relId, thickness });
  }

  store.dispatch(
    setExportImageProgress({
      messages: [],
      numTiles: 0,
      numTilesRendered: 0,
    }),
  );

  await window.ipcRenderer.invoke<ipc.ExportImage>(
    ipc.exportImage,
    { background: new Color(state.graphBackground).hexa(), graphs },
    opts,
  );
};

const getDocument = (): Document => {
  const s = store.getState();
  return {
    background: s.graphBackground,
    center: s.center,
    foreground: s.graphForeground,
    graphs: s.graphs.allIds.map((id) => {
      const g = s.graphs.byId[id];
      return {
        color: g.color,
        relation: g.relation,
        show: g.show,
        thickness: g.thickness,
      };
    }),
    version: 1,
    zoomLevel: s.zoomLevel,
  };
};

const requestRelation = async (
  rel: string,
  graphId: string,
  highRes: boolean,
): Promise<RequestRelationResult> => {
  return await window.ipcRenderer.invoke<ipc.RequestRelation>(
    ipc.requestRelation,
    rel,
    graphId,
    highRes,
  );
};

let sentViewOptions: ipc.ViewOptions | undefined;

const sendViewOptions = () => {
  const { highRes, showAxes, showMajorGrid, showMinorGrid } = store.getState();
  const viewOptions = { highRes, showAxes, showMajorGrid, showMinorGrid };
  if (isEqual(viewOptions, sentViewOptions)) return;

  sentViewOptions = viewOptions;
  window.ipcRenderer.invoke<ipc.ViewOptionsChanged>(
    ipc.viewOptionsChanged,
    viewOptions,
  );
};

const showSaveDialog = async (path: string): Promise<string | undefined> => {
  return await window.ipcRenderer.invoke<ipc.ShowSaveDialog>(
    ipc.showSaveDialog,
    path,
  );
};

const MainWindow = () => {
  const dispatch = useDispatch();
  const center = useSelector((s) => s.center);
  const exportImageOpts = useSelector((s) => s.lastExportImageOpts);
  const graphViewRef = useRef<HTMLDivElement>(null);
  const highRes = useSelector((s) => s.highRes);
  const showColorsDialog = useSelector((s) => s.showColorsDialog);
  const showExportImageDialog = useSelector((s) => s.showExportImageDialog);
  const showGoToDialog = useSelector((s) => s.showGoToDialog);
  const theme = useSystemTheme();
  const zoomLevel = useSelector((s) => s.zoomLevel);

  const focusGraphView = useCallback(() => {
    graphViewRef.current?.focus();
  }, []);

  const requestRelationInner = useCallback(
    (rel: string, graphId: string) => {
      return requestRelation(rel, graphId, highRes);
    },
    [highRes],
  );

  useEffect(() => {
    (async function () {
      const path =
        await window.ipcRenderer.invoke<ipc.GetDefaultExportImagePath>(
          ipc.getDefaultExportImagePath,
        );
      store.dispatch(
        setLastExportImageOpts({
          ...exportImageOpts,
          path,
        }),
      );
    })();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    (async () => {
      const { allIds, byId } = store.getState().graphs;
      for (const id of allIds) {
        const { relation } = byId[id];
        const result = await requestRelation(relation, id, highRes);
        dispatch(setGraphRelation(id, result.ok ?? null, relation, true));
      }
    })();
  }, [highRes]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <FluentProvider style={{ height: "100%" }} theme={theme}>
      <div
        style={{
          ...frostedGlassVariables(theme),
          display: "grid",
          gridTemplateColumns: "minmax(0, 1fr)",
          gridTemplateRows: "auto minmax(0, 1fr)",
          height: "100%",
        }}
      >
        <div
          style={{
            boxShadow: tokens.shadow4,
            gridColumn: 1,
            gridRow: 1,
            position: "relative",
            zIndex: 2000, // To show on top of the <GraphView>.
          }}
        >
          {/* A backdrop filter on the parent would confine the dragged bar's backdrop to it. */}
          <div
            style={{
              ...frostedGlass,
              inset: 0,
              position: "absolute",
              zIndex: -1,
            }}
          />
          <TitleBar />
          <GraphBars
            focusGraphView={focusGraphView}
            requestRelation={requestRelationInner}
          />
          <CommandBar />
        </div>
        <GraphView ref={graphViewRef} />
      </div>
      {showColorsDialog && (
        <ColorsDialog dismiss={() => dispatch(setShowColorsDialog(false))} />
      )}
      {showExportImageDialog && (
        <RenderDialog
          abort={abortExportImage}
          dismiss={() => dispatch(setShowExportImageDialog(false))}
          exportImage={exportImage}
          opts={exportImageOpts}
          saveOpts={(opts) => {
            dispatch(setLastExportImageOpts(opts));
          }}
          showSaveDialog={showSaveDialog}
        />
      )}
      {showGoToDialog && (
        <GoToDialog
          center={center}
          dismiss={() => dispatch(setShowGoToDialog(false))}
          goTo={(center, zoomLevel) => {
            store.dispatch(setCenter(center));
            store.dispatch(setZoomLevel(zoomLevel));
            store.dispatch(setResetView(true));
          }}
          zoomLevel={zoomLevel}
        />
      )}
    </FluentProvider>
  );
};

createRoot(document.getElementById("app") as HTMLElement).render(
  <StrictMode>
    <Provider store={store}>
      <MainWindow />
    </Provider>
  </StrictMode>,
);

window.ipcRenderer.on<ipc.CommandInvoked>(ipc.commandInvoked, (_, item) => {
  const state = store.getState();
  switch (item) {
    case Command.HighResolution:
      store.dispatch(setHighRes(!state.highRes));
      break;
    case Command.ShowAxes:
      store.dispatch(setShowAxes(!state.showAxes));
      break;
    case Command.ShowMajorGrid:
      store.dispatch(setShowMajorGrid(!state.showMajorGrid));
      break;
    case Command.ShowMinorGrid:
      store.dispatch(setShowMinorGrid(!state.showMinorGrid));
      break;
  }
});

window.ipcRenderer.on<ipc.ExportImageStatusChanged>(
  ipc.exportImageStatusChanged,
  (_, progress) => {
    store.dispatch(setExportImageProgress(progress));
  },
);

window.ipcRenderer.on<ipc.GraphingStatusChanged>(
  ipc.graphingStatusChanged,
  (_, relId, processing) => {
    if (processing) {
      store.dispatch(addProcessingRelId(relId));
    } else {
      store.dispatch(removeProcessingRelId(relId));
    }
  },
);

window.ipcRenderer.on<ipc.InitiateSave>(ipc.initiateSave, (_, to) => {
  window.ipcRenderer.invoke<ipc.RequestSave>(
    ipc.requestSave,
    getDocument(),
    to,
  );
});

window.ipcRenderer.on<ipc.InitiateUnload>(ipc.initiateUnload, () => {
  window.ipcRenderer.invoke<ipc.RequestUnload>(
    ipc.requestUnload,
    getDocument(),
  );
});

window.ipcRenderer.on<ipc.Load>(ipc.load, (_, state) => {
  store.dispatch(removeAllGraphs());
  store.dispatch(setCenter(state.center as [number, number]));
  store.dispatch(setZoomLevel(state.zoomLevel));
  store.dispatch(setResetView(true));
  store.dispatch(setGraphBackground(state.background));
  store.dispatch(setGraphForeground(state.foreground));
  for (const g of state.graphs) {
    store.dispatch(addGraph(g));
  }
});

window.ipcRenderer.on<ipc.TitleChanged>(ipc.titleChanged, (_, title) => {
  store.dispatch(setTitle(title));
});

store.subscribe(sendViewOptions);
sendViewOptions();

window.ipcRenderer.invoke<ipc.Ready>(ipc.ready);
