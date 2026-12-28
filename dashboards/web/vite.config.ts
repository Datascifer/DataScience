import { defineConfig } from "vite";
export default defineConfig({
  base: "./",
  server: { fs: { allow: [".."] } },
  build: {
    rollupOptions: { input: ["index.html", "matrix.html", "flows.html"] },
  },
});
