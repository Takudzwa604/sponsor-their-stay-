import { defineConfig } from "vite";

// BASE_PATH is set by the GitHub Pages workflow to "/<repo-name>/"; local dev and preview use "/".
export default defineConfig({
  base: process.env.BASE_PATH ?? "/",
  build: { chunkSizeWarningLimit: 1000 },
});
