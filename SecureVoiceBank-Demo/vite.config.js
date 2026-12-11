import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backendHttp = process.env.VITE_BACKEND_URL || "http://127.0.0.1:8000";
const backendWs = backendHttp.replace(/^http/, "ws");
const devPort = Number(process.env.VITE_PORT || 5173);

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: devPort,
    strictPort: !process.env.VITE_PORT,
    proxy: {
      "/api": {
        target: backendHttp,
        changeOrigin: true,
      },
      "/ws": {
        target: backendWs,
        ws: true,
        changeOrigin: true,
      },
    },
  },
});
