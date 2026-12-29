export function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function easeInOutCubic(t: number): number {
  const x = clamp01(t);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

export function easeOutQuart(t: number): number {
  const x = clamp01(t);
  return 1 - Math.pow(1 - x, 4);
}

/**
 * Diverging color scale: negative -> coral/orange, zero -> neutral, positive -> sky/cyan.
 */
export function divergingRgb(value: number, maxAbs = 1, isDark = true): [number, number, number] {
  const norm = Math.max(-1, Math.min(1, value / Math.max(1e-6, maxAbs)));
  const neutral: [number, number, number] = isDark ? [51, 65, 85] : [226, 232, 240];
  const pos: [number, number, number] = isDark ? [56, 189, 248] : [2, 132, 199];
  const neg: [number, number, number] = isDark ? [251, 146, 60] : [234, 88, 12];
  const target = norm >= 0 ? pos : neg;
  const t = Math.abs(norm);
  return [
    Math.round(lerp(neutral[0], target[0], t)),
    Math.round(lerp(neutral[1], target[1], t)),
    Math.round(lerp(neutral[2], target[2], t)),
  ];
}

export function divergingColor(value: number, maxAbs = 1, alpha = 1, isDark = true): string {
  const [r, g, b] = divergingRgb(value, maxAbs, isDark);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/**
 * Gate valve color: 0 (closed) -> dim slate, 1 (open) -> glowing emerald/amber/sky.
 */
export function gateColor(value01: number, hueRgb: [number, number, number], isDark = true): string {
  const v = clamp01(value01);
  const base: [number, number, number] = isDark ? [30, 41, 59] : [226, 232, 240];
  const r = Math.round(lerp(base[0], hueRgb[0], v));
  const g = Math.round(lerp(base[1], hueRgb[1], v));
  const b = Math.round(lerp(base[2], hueRgb[2], v));
  return `rgb(${r}, ${g}, ${b})`;
}

export function formatNum(v: number | undefined, decimals = 2): string {
  if (v === undefined || !Number.isFinite(v)) return '—';
  return v.toFixed(decimals);
}
