import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Base matches the GitHub Pages repository name for project-site hosting.
export default defineConfig({
  base: '/nn-playground/',
  plugins: [react()],
  build: {
    outDir: 'dist',
    assetsInlineLimit: 4096,
    rollupOptions: {
      output: {
        manualChunks: {
          vendor: ['react', 'react-dom', 'react-router-dom', 'zustand'],
          katex: ['katex'],
          charts: ['chart.js'],
        },
      },
    },
  },
  test: {
    globals: true,
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
});
