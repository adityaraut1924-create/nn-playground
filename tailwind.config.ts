import type { Config } from 'tailwindcss';

export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      fontFamily: {
        sans: [
          'ui-sans-serif',
          'system-ui',
          '-apple-system',
          'BlinkMacSystemFont',
          '"Segoe UI"',
          'Roboto',
          '"Helvetica Neue"',
          'Arial',
          'sans-serif',
        ],
        mono: [
          'ui-monospace',
          'SFMono-Regular',
          'Menlo',
          'Monaco',
          'Consolas',
          '"Liberation Mono"',
          'monospace',
        ],
      },
      colors: {
        forward: {
          DEFAULT: '#0ea5e9',
          dark: '#38bdf8',
        },
        backward: {
          DEFAULT: '#f97316',
          dark: '#fb923c',
        },
        update: {
          DEFAULT: '#10b981',
          dark: '#34d399',
        },
        surface: {
          light: '#ffffff',
          dark: '#0f172a',
        },
      },
      boxShadow: {
        panel: '0 1px 3px rgba(15, 23, 42, 0.08), 0 1px 2px rgba(15, 23, 42, 0.04)',
        'panel-dark': '0 1px 3px rgba(0, 0, 0, 0.4)',
      },
    },
  },
  plugins: [],
} satisfies Config;
