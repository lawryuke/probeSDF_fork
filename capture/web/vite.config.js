import { defineConfig } from "vite";
const api = "http://127.0.0.1:8080";
export default defineConfig({
  server: { proxy: { "/jobs": api, "/demo": api } },
});
