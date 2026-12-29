import React, { useEffect, useRef } from 'react';
import type { MLPSample } from '../engine/mlp/mlpNetwork';

interface DecisionBoundaryProps {
  samples: MLPSample[];
  predict: (x: number[]) => number;
  version: number; // bumped every epoch to trigger recompute
  highlightPoint?: number[] | null;
  isDark: boolean;
  resolution?: number;
}

export const DecisionBoundary: React.FC<DecisionBoundaryProps> = ({
  samples,
  predict,
  version,
  highlightPoint,
  isDark,
  resolution = 46,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const size = 240;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    canvas.style.width = '100%';
    canvas.style.height = 'auto';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Draw decision boundary heatmap using offscreen imageData for smoothness & speed
    const off = document.createElement('canvas');
    off.width = resolution;
    off.height = resolution;
    const octx = off.getContext('2d');
    if (octx) {
      const img = octx.createImageData(resolution, resolution);
      const data = img.data;
      const minX = -1.15;
      const maxX = 1.15;
      for (let py = 0; py < resolution; py++) {
        const y = maxX - (py / (resolution - 1)) * (maxX - minX);
        for (let px = 0; px < resolution; px++) {
          const x = minX + (px / (resolution - 1)) * (maxX - minX);
          const p = Math.max(0, Math.min(1, predict([x, y])));
          const idx = (py * resolution + px) * 4;
          if (isDark) {
            // Orange (#fb923c) <-> slate (#1e293b) <-> sky (#38bdf8)
            const r = Math.round(p < 0.5 ? 234 + (30 - 234) * (p * 2) : 30 + (14 - 30) * ((p - 0.5) * 2));
            const g = Math.round(p < 0.5 ? 88 + (41 - 88) * (p * 2) : 41 + (165 - 41) * ((p - 0.5) * 2));
            const b = Math.round(p < 0.5 ? 12 + (59 - 12) * (p * 2) : 59 + (233 - 59) * ((p - 0.5) * 2));
            data[idx] = r;
            data[idx + 1] = g;
            data[idx + 2] = b;
            data[idx + 3] = 205;
          } else {
            // Warm peach <-> crisp white <-> sky blue
            const r = Math.round(p < 0.5 ? 251 + (248 - 251) * (p * 2) : 248 + (56 - 248) * ((p - 0.5) * 2));
            const g = Math.round(p < 0.5 ? 146 + (250 - 146) * (p * 2) : 250 + (189 - 250) * ((p - 0.5) * 2));
            const b = Math.round(p < 0.5 ? 60 + (252 - 60) * (p * 2) : 252 + (248 - 252) * ((p - 0.5) * 2));
            data[idx] = r;
            data[idx + 1] = g;
            data[idx + 2] = b;
            data[idx + 3] = 215;
          }
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.clearRect(0, 0, size, size);
      ctx.drawImage(off, 0, 0, size, size);
    }

    // Subtle axes
    ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.16)' : 'rgba(15,23,42,0.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(size / 2, 0);
    ctx.lineTo(size / 2, size);
    ctx.moveTo(0, size / 2);
    ctx.lineTo(size, size / 2);
    ctx.stroke();

    const toPx = (x: number, y: number): [number, number] => [
      ((x + 1.15) / 2.3) * size,
      ((1.15 - y) / 2.3) * size,
    ];

    // Overlay data points
    for (const s of samples) {
      const [px, py] = toPx(s.input[0], s.input[1]);
      const cls = s.target[0] >= 0.5 ? 1 : 0;
      ctx.beginPath();
      ctx.arc(px, py, 3.8, 0, Math.PI * 2);
      ctx.fillStyle = cls === 1 ? '#0284c7' : '#ea580c';
      ctx.fill();
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = isDark ? '#0f172a' : '#ffffff';
      ctx.stroke();
    }

    // Highlight active inspected point
    if (highlightPoint && highlightPoint.length >= 2) {
      const [hx, hy] = toPx(highlightPoint[0], highlightPoint[1]);
      ctx.beginPath();
      ctx.arc(hx, hy, 8, 0, Math.PI * 2);
      ctx.strokeStyle = '#facc15';
      ctx.lineWidth = 2.6;
      ctx.stroke();
    }
  }, [samples, predict, version, highlightPoint, isDark, resolution]);

  return (
    <canvas
      ref={canvasRef}
      className="w-full max-w-[260px] aspect-square rounded-lg border border-slate-200 dark:border-slate-700 mx-auto block"
      aria-label="2D decision boundary heatmap"
    />
  );
};
