import React, { useEffect, useRef } from 'react';
import { divergingColor } from './easing';

interface WeightHeatmapProps {
  title: string;
  matrix: number[][];
  isDark: boolean;
}

export const WeightHeatmap: React.FC<WeightHeatmapProps> = ({ title, matrix, isDark }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || matrix.length === 0 || matrix[0].length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const rows = Math.min(matrix.length, 10);
    const cols = Math.min(matrix[0].length, 10);
    const cell = 14;
    const w = cols * cell;
    const h = rows * cell;
    canvas.width = w;
    canvas.height = h;
    ctx.clearRect(0, 0, w, h);

    let maxAbs = 0.25;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        maxAbs = Math.max(maxAbs, Math.abs(matrix[r][c] ?? 0));
      }
    }

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const val = matrix[r][c] ?? 0;
        ctx.fillStyle = divergingColor(val, maxAbs, 1, isDark);
        ctx.fillRect(c * cell + 1, r * cell + 1, cell - 2, cell - 2);
      }
    }
  }, [matrix, isDark]);

  if (matrix.length === 0) return null;

  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center justify-between text-[11px]">
        <span className="font-semibold text-slate-600 dark:text-slate-300">{title}</span>
        <span className="font-mono text-slate-400">
          {matrix.length}×{matrix[0]?.length ?? 0}
        </span>
      </div>
      <canvas
        ref={canvasRef}
        className="rounded border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-900 max-w-full"
        style={{ imageRendering: 'pixelated' }}
      />
    </div>
  );
};
