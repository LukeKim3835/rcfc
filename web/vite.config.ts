import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `npm run build` writes web/dist, which `rcfc serve` serves at http://<laptop>:8000/.
// `npm run dev` (port 5173) forwards API calls to a running `rcfc serve` on port 8000.
const backend = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  build: { outDir: "dist", emptyOutDir: true },
  server: {
    host: true,
    proxy: {
      "/api": backend,
      "/stream.mjpg": backend,
      "/ws": { target: backend, ws: true },
    },
  },
});
