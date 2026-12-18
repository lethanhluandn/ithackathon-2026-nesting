import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Tauri: fixed port 5173, do not clear Rust's log output
export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  server: { port: 5173, strictPort: true, watch: { ignored: ["**/src-tauri/**"] } },
  build: { outDir: "dist", target: "es2022" },
});
