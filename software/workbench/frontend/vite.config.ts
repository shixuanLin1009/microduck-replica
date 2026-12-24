import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [react()],
  // changeOrigin stays off so the backend sees the page's own host in its same-origin check.
  server: {
    proxy: {
      '/api': { target: 'http://127.0.0.1:8200', changeOrigin: false },
      '/viser': { target: 'http://127.0.0.1:8200', changeOrigin: false, ws: true },
    },
  },
  build: { chunkSizeWarningLimit: 1200 },
});
