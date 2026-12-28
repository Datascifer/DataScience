import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "./browser",
  use: {
    baseURL: "http://127.0.0.1:4180",
    launchOptions: { executablePath: process.env.CHROMIUM_PATH },
  },
  webServer: {
    command: "npx vite preview --host 127.0.0.1 --port 4180 --strictPort",
    url: "http://127.0.0.1:4180",
  },
});
