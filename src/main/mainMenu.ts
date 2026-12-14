import { Menu, MenuItemConstructorOptions, screen, shell } from "electron";
import { Command } from "../common/command";
import { ViewOptions } from "../common/ipc";

/** The state that the main menu shows. */
export interface MenuState {
  /** Whether any relation is being graphed. */
  graphing: boolean;
  rendererIsReady: boolean;
  viewOptions: ViewOptions;
}

let isRetina: boolean | undefined;

export function isCommandEnabled(command: Command, state: MenuState): boolean {
  switch (command) {
    case Command.AbortGraphing:
      return state.graphing;

    case Command.HighResolution:
    case Command.NewDocument:
    case Command.Open:
    case Command.OpenFromClipboard:
    case Command.Save:
    case Command.SaveAs:
    case Command.SaveToClipboard:
    case Command.ShowAxes:
    case Command.ShowMajorGrid:
    case Command.ShowMinorGrid:
      return state.rendererIsReady;

    case Command.Settings:
      return true;
  }
}

export function createMainMenu(
  state: MenuState,
  invoke: (command: Command) => void,
): Menu {
  // https://www.electronjs.org/docs/api/menu#examples
  // https://github.com/electron/electron/blob/main/lib/browser/api/menu-item-roles.ts
  const isMac = process.platform === "darwin";
  // Determined once, so that the High Resolution item does not disappear while it is checked.
  isRetina ??= screen.getPrimaryDisplay().scaleFactor === 2;
  const commandItem = (command: Command) => ({
    id: command,
    enabled: isCommandEnabled(command, state),
    click: () => invoke(command),
  });
  const settings = {
    ...commandItem(Command.Settings),
    label: "Se&ttings…",
    accelerator: "CmdOrCtrl+,",
  };
  return Menu.buildFromTemplate([
    ...(isMac
      ? [
          {
            role: "appMenu",
            // The default items plus Settings.
            submenu: [
              { role: "about" },
              { type: "separator" },
              settings,
              { type: "separator" },
              { role: "services" },
              { type: "separator" },
              { role: "hide" },
              { role: "hideOthers" },
              { role: "unhide" },
              { type: "separator" },
              { role: "quit" },
            ],
          },
        ]
      : []),
    {
      role: "fileMenu",
      label: "&File",
      submenu: [
        {
          ...commandItem(Command.NewDocument),
          label: "&New",
          accelerator: "CmdOrCtrl+N",
        },
        {
          ...commandItem(Command.Open),
          label: "&Open…",
          accelerator: "CmdOrCtrl+O",
        },
        // {
        //   ...commandItem(Command.OpenFromClipboard),
        //   label: "Open from Clipboard",
        // },
        { type: "separator" },
        // The Close menu is required for closing the about panel.
        { role: "close" },
        {
          ...commandItem(Command.Save),
          label: "&Save",
          accelerator: "CmdOrCtrl+S",
        },
        {
          ...commandItem(Command.SaveAs),
          label: "Save &As…",
          accelerator: "CmdOrCtrl+Shift+S",
        },
        // {
        //   ...commandItem(Command.SaveToClipboard),
        //   label: "Save to Clipboard",
        // },
        { type: "separator" },
        ...(isMac ? [] : [settings, { type: "separator" }, { role: "quit" }]),
      ],
    },
    { role: "editMenu", label: "&Edit" },
    {
      label: "&Graph",
      submenu: [
        {
          ...commandItem(Command.ShowAxes),
          label: "Show &Axes",
          accelerator: isMac ? "Cmd+1" : "Alt+1",
          type: "checkbox",
          checked: state.viewOptions.showAxes,
        },
        {
          ...commandItem(Command.ShowMajorGrid),
          label: "Show Major &Grid",
          accelerator: isMac ? "Cmd+2" : "Alt+2",
          type: "checkbox",
          checked: state.viewOptions.showMajorGrid,
        },
        {
          ...commandItem(Command.ShowMinorGrid),
          label: "Show &Minor Grid",
          accelerator: isMac ? "Cmd+3" : "Alt+3",
          type: "checkbox",
          checked: state.viewOptions.showMinorGrid,
        },
        {
          type: "separator",
        },
        ...(isRetina
          ? [
              {
                ...commandItem(Command.HighResolution),
                label: "&High Resolution",
                type: "checkbox",
                checked: state.viewOptions.highRes,
              },
            ]
          : []),
        {
          type: "separator",
        },
        {
          ...commandItem(Command.AbortGraphing),
          label: "A&bort Graphing",
          accelerator: "CmdOrCtrl+.",
        },
      ],
    },
    {
      role: "windowMenu",
      label: "&Window",
      submenu: [
        ...(isMac ? [{ role: "minimize" }, { role: "zoom" }] : []),
        // On macOS, it seems common to place the Toggle Full Screen menu under the Window menu
        // if there is nothing else to be placed under the View menu.
        { role: "togglefullscreen", label: "Toggle &Full Screen" },
        { type: "separator" },
        ...(isMac ? [{ role: "front" }] : []),
      ],
    },
    {
      role: "help",
      label: "&Help",
      submenu: [
        {
          label: "Graphest &Help",
          accelerator: isMac ? "" : "F1",
          click: async () => {
            await shell.openExternal(
              "https://unageek.github.io/graphest/guide/",
            );
          },
        },
        { type: "separator" },
        {
          label: "What's New",
          click: async () => {
            await shell.openExternal(
              "https://github.com/unageek/graphest/releases",
            );
          },
        },
        {
          label: "Example Relations",
          click: async () => {
            await shell.openExternal(
              "https://github.com/unageek/graphest/blob/main/Examples.md",
            );
          },
        },
        { type: "separator" },
        { role: "toggleDevTools" },
        { type: "separator" },
        ...(isMac ? [] : [{ role: "about" }]),
      ],
    },
  ] as MenuItemConstructorOptions[]);
}
