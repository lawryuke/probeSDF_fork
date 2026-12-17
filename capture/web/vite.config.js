import { defineConfig } from "vite";

// The UI server forwards HTTP and SSE to the processing host. The browser
// keeps its private job cookie on its own origin, including on Android.
const target = process.env.CAPTURE_API_URL || "http://127.0.0.1:8080";
const listener = {
  host: process.env.CAPTURE_CLIENT_HOST || "127.0.0.1",
  port: Number(process.env.CAPTURE_CLIENT_PORT || 5173),
  strictPort: true,
  proxy: Object.fromEntries(
    ["/health", "/jobs", "/demo"].map(path => [path, { target, changeOrigin: true }]),
  ),
};
export default defineConfig({ server: listener, preview: listener });
