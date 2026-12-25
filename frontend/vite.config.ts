import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/health': 'http://127.0.0.1:8787',
      '/calls': 'http://127.0.0.1:8787',
      '/metrics': 'http://127.0.0.1:8787',
      '/benchmarks': 'http://127.0.0.1:8787',
      '/stream': 'http://127.0.0.1:8787',
      '/system': 'http://127.0.0.1:8787',
      '/v1': 'http://127.0.0.1:8787',
      '/api': 'http://127.0.0.1:8787',
    },
  },
});
