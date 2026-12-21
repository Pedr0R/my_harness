"use strict";

const { contextBridge, ipcRenderer } = require("electron");

const desktopBridge = Object.freeze({
  isDesktop: true,
  platform: process.platform,
  electronVersion: process.versions.electron || "",
  selectWorkspaceFolder: () => ipcRenderer.invoke("myhns:select-workspace"),
  openExternal: (url) => ipcRenderer.invoke("myhns:open-external", url),
});

contextBridge.exposeInMainWorld("myhnsDesktop", desktopBridge);
