// The LCSS v2.2 exam alone, apart from the public game: npx vite build -c vite.exam.config.ts
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  publicDir: false,
  build: {
    outDir: "../runs/tmp/lcss22-web",
    emptyOutDir: true,
    rollupOptions: { input: "exam.html" },
  },
});
