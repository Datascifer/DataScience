import { defineConfig } from "@playwright/test";
const server = (command, port) => ({
  command,
  url: "http://127.0.0.1:" + port,
  timeout: 90000,
});
export default defineConfig({
  testDir: "./browser",
  use: {
    baseURL: "http://127.0.0.1:4180",
    launchOptions: { executablePath: process.env.CHROMIUM_PATH },
  },
  webServer: [
    server("npx vite preview --host 127.0.0.1 --port 4180 --strictPort", 4180),
    server("npm run start:portal -- -H 127.0.0.1 -p 3008", 3008),
    server("cd ../python && python dispatch.py", 8050),
    server("cd ../python && shiny run --port 8009 shiny_app.py", 8009),
  ],
});
