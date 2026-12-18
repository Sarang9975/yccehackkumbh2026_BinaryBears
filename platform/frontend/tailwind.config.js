/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        serif: ['"Instrument Serif"', 'Georgia', 'serif'],
        sans: ['"Plus Jakarta Sans"', 'Inter', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'Fira Code', 'ui-monospace', 'monospace'],
      },
      colors: {
        obsidian: '#09090B',
        surface1: '#101115',
        surface2: '#16181F',
        surface3: '#1F222C',
        cinema: '#06070A',
      },
    },
  },
  plugins: [],
};
