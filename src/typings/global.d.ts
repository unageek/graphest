declare module "*.css";

interface Window {
  ipcRenderer: import("../common/ipc").IpcRenderer;
  platform: string;
}
