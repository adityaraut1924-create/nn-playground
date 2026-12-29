import React, { useEffect, useRef, useState } from 'react';
import { canvasTo28x28 } from '../../datasets/mnistSubset';

interface DigitDrawerProps {
  onPredict: (pixels: number[]) => void;
  onClear?: () => void;
  predictionProbs: number[] | null;
}

export const DigitDrawer: React.FC<DigitDrawerProps> = ({
  onPredict,
  onClear,
  predictionProbs,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawingRef = useRef(false);
  const [hasInk, setHasInk] = useState(false);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }, []);

  const getPos = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * canvas.width,
      y: ((e.clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const startDraw = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;
    drawingRef.current = true;
    const { x, y } = getPos(e);
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 14;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + 0.1, y + 0.1);
    ctx.stroke();
    setHasInk(true);
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const moveDraw = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return;
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;
    const { x, y } = getPos(e);
    ctx.lineTo(x, y);
    ctx.stroke();
  };

  const endDraw = () => {
    if (!drawingRef.current) return;
    drawingRef.current = false;
    if (canvasRef.current) {
      onPredict(canvasTo28x28(canvasRef.current));
    }
  };

  const clear = () => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setHasInk(false);
    onClear?.();
  };

  let topDigit = -1;
  let topProb = 0;
  if (predictionProbs && predictionProbs.length === 10) {
    predictionProbs.forEach((p, idx) => {
      if (p > topProb) {
        topProb = p;
        topDigit = idx;
      }
    });
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
          Draw Any Digit (0–9)
        </span>
        <button
          type="button"
          onClick={clear}
          className="text-xs font-semibold text-rose-500 hover:text-rose-400"
        >
          Clear
        </button>
      </div>

      <div className="flex flex-col items-center gap-2">
        <canvas
          ref={canvasRef}
          width={168}
          height={168}
          onPointerDown={startDraw}
          onPointerMove={moveDraw}
          onPointerUp={endDraw}
          onPointerCancel={endDraw}
          className="w-[168px] h-[168px] bg-black rounded-xl border-2 border-slate-300 dark:border-slate-700 touch-none cursor-crosshair"
        />
        {!hasInk && (
          <p className="text-[11px] text-slate-500 dark:text-slate-400 text-center">
            Sketch a digit above to run a live 784→128→64→32→10 forward pass.
          </p>
        )}
      </div>

      {/* Sprite sheet preview of bundled 0-9 templates */}
      <div className="space-y-1">
        <div className="text-[10.5px] font-semibold uppercase tracking-wide text-slate-400">
          Bundled Sprite Templates
        </div>
        <img
          src={`${import.meta.env.BASE_URL}mnist-sprite.svg`}
          alt="Bundled digits 0 through 9"
          className="w-full rounded border border-slate-200 dark:border-slate-700"
        />
      </div>

      {/* Top softmax probability bars */}
      {predictionProbs && predictionProbs.length === 10 && (
        <div className="space-y-1.5 pt-1">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-slate-600 dark:text-slate-300">
              Softmax Output
            </span>
            {topDigit >= 0 && (
              <span className="font-mono font-bold text-emerald-600 dark:text-emerald-400">
                Pred: {topDigit} ({(topProb * 100).toFixed(1)}%)
              </span>
            )}
          </div>
          <div className="grid grid-cols-5 gap-1.5">
            {predictionProbs.map((p, d) => (
              <div key={d} className="flex flex-col items-center gap-0.5">
                <div className="w-full h-10 bg-slate-100 dark:bg-slate-800 rounded flex items-end overflow-hidden border border-slate-200 dark:border-slate-700">
                  <div
                    className={`w-full transition-all duration-150 ${
                      d === topDigit ? 'bg-emerald-500' : 'bg-sky-500/70'
                    }`}
                    style={{ height: `${Math.max(2, Math.round(p * 100))}%` }}
                  />
                </div>
                <span className="text-[10px] font-mono font-semibold text-slate-600 dark:text-slate-300">
                  {d}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
