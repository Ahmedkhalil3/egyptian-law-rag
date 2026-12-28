import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// "npm run dev" serves the page with live reload and passes /api to the Python server,
// which must be running on port 8000:  uv run python -m egyptian_law_rag.web
// "npm run build" writes the finished page to dist/, which the Python server shows by itself.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
});
