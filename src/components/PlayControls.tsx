import React from 'react';
import type { TimeScaleMode } from '../engine/types';
import { Slider } from './Slider';

interface PlayControlsProps {
  isPlaying: boolean;
  onTogglePlay: () => void;
  onStep: () => void;
  onReset: () => void;
  onReplaySample: () => void;
  timeScale: TimeScaleMode;
  onTimeScaleChange: (mode: TimeScaleMode) => void;
  speed: number;
  onSpeedChange: (speed: number) => void;
  epoch: number;
  canReplay: boolean;
}

const MODES: Array<{ id: TimeScaleMode; label: string; hint: string }> = [
  { id: 'neuron', label: 'Neuron', hint: 'Single sample, step neuron-by-neuron' },
  { id: 'pass', label: 'Pass', hint: 'Full forward → backprop → update pulses' },
  { id: 'epoch', label: 'Epoch', hint: 'Train many samples/sec with live curves' },
];

export const PlayControls: React.FC<PlayControlsProps> = ({
  isPlaying,
  onTogglePlay,
  onStep,
  onReset,
  onReplaySample,
  timeScale,
  onTimeScaleChange,
  speed,
  onSpeedChange,
  epoch,
  canReplay,
}) => {
  return (
    <div className="flex flex-wrap items-center gap-3 px-4 py-3 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl shadow-panel dark:shadow-panel-dark">
      {/* Transport buttons */}
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={onTogglePlay}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold text-white bg-sky-600 hover:bg-sky-500 active:bg-sky-700 transition-colors focus:outline-none focus:ring-2 focus:ring-sky-400"
          title="Play / Pause (Space)"
        >
          {isPlaying ? (
            <>
              <svg className="w-4 h-4 fill-current" viewBox="0 0 16 16">
                <rect x="3" y="2" width="4" height="12" rx="1" />
                <rect x="9" y="2" width="4" height="12" rx="1" />
              </svg>
              Pause
            </>
          ) : (
            <>
              <svg className="w-4 h-4 fill-current" viewBox="0 0 16 16">
                <path d="M4 2.5l9.5 5.5L4 13.5V2.5z" />
              </svg>
              Play
            </>
          )}
        </button>

        <button
          type="button"
          onClick={onStep}
          className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-sm font-semibold bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-800 dark:text-slate-100 border border-slate-200 dark:border-slate-700 transition-colors"
          title="Step forward (Right Arrow)"
        >
          <svg className="w-4 h-4 fill-current" viewBox="0 0 16 16">
            <path d="M2.5 3l6.5 5-6.5 5V3zm8 0h2.5v10h-2.5V3z" />
          </svg>
          Step
        </button>

        <button
          type="button"
          onClick={onReplaySample}
          disabled={!canReplay}
          className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-sm font-medium bg-amber-50 hover:bg-amber-100 dark:bg-amber-950/40 dark:hover:bg-amber-900/50 text-amber-800 dark:text-amber-200 border border-amber-200 dark:border-amber-800/70 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          title="Drop into Pass mode to replay the last epoch's traced sample"
        >
          <svg className="w-4 h-4 stroke-current" fill="none" strokeWidth="1.8" viewBox="0 0 16 16">
            <path d="M3 8a5 5 0 1 1 1.5 3.5" strokeLinecap="round" />
            <path d="M3 4.5V8h3.5" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          Replay
        </button>

        <button
          type="button"
          onClick={onReset}
          className="inline-flex items-center gap-1 px-3 py-2 rounded-lg text-sm font-medium bg-slate-100 hover:bg-rose-100 dark:bg-slate-800 dark:hover:bg-rose-950/60 text-slate-700 hover:text-rose-700 dark:text-slate-200 dark:hover:text-rose-300 border border-slate-200 dark:border-slate-700 transition-colors"
          title="Reset weights and training history"
        >
          Reset
        </button>
      </div>

      {/* Time-scale switcher */}
      <div className="flex items-center rounded-lg p-0.5 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700">
        {MODES.map((m) => {
          const active = timeScale === m.id;
          return (
            <button
              key={m.id}
              type="button"
              onClick={() => onTimeScaleChange(m.id)}
              title={m.hint}
              className={`px-2.5 py-1.5 rounded-md text-xs font-semibold transition-colors ${
                active
                  ? 'bg-white dark:bg-slate-900 text-sky-600 dark:text-sky-400 shadow-sm'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
              }`}
            >
              {m.label}
            </button>
          );
        })}
      </div>

      {/* Speed slider */}
      <div className="w-28 sm:w-32">
        <Slider
          label="Speed"
          value={speed}
          min={1}
          max={10}
          step={1}
          formatValue={(v) => `${v}×`}
          onChange={onSpeedChange}
        />
      </div>

      {/* Epoch counter */}
      <div className="ml-auto flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700">
        <span className="text-[11px] uppercase tracking-wider font-semibold text-slate-500 dark:text-slate-400">
          Epoch
        </span>
        <span className="font-mono text-base font-bold text-slate-900 dark:text-white min-w-[2.5ch] text-right">
          {epoch}
        </span>
      </div>
    </div>
  );
};
