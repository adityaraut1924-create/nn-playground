import React from 'react';
import { Slider } from '../../components/Slider';
import type { ControlPanelProps } from '../registry';

export interface LstmConfig {
  hiddenSize: number;
  seqLen: number;
  forgetBias: number;
  learningRate: number;
  batchSize: number;
}

export const LstmControlPanel: React.FC<ControlPanelProps<LstmConfig>> = ({
  config,
  onChange,
  parameterCount,
  activeDatasetId,
  onDatasetChange,
}) => {
  return (
    <div className="space-y-4">
      <div className="space-y-1.5">
        <span className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
          Nursery Rhyme Corpus
        </span>
        <div className="flex flex-col gap-1.5">
          {[
            { id: 'twinkle', label: 'Twinkle Little Star' },
            { id: 'rowboat', label: 'Row Your Boat' },
            { id: 'mary', label: 'Mary Had a Lamb' },
          ].map((d) => (
            <button
              key={d.id}
              type="button"
              onClick={() => onDatasetChange(d.id)}
              className={`px-3 py-2 rounded-lg text-left text-xs font-semibold border transition-colors ${
                activeDatasetId === d.id
                  ? 'bg-emerald-600 text-white border-emerald-600'
                  : 'bg-slate-50 dark:bg-slate-800 text-slate-700 dark:text-slate-200 border-slate-200 dark:border-slate-700 hover:border-emerald-400'
              }`}
            >
              {d.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-3 py-2 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
        <div className="text-[10.5px] uppercase tracking-wide font-semibold text-slate-400">
          4-Gate Memory Cell
        </div>
        <div className="font-mono text-xs font-bold text-slate-800 dark:text-slate-100 mt-0.5">
          char → LSTM({config.hiddenSize}) × {config.seqLen} → softmax
        </div>
        <div className="text-[10.5px] font-mono text-slate-500 dark:text-slate-400 mt-0.5">
          {parameterCount.toLocaleString()} gate parameters
        </div>
      </div>

      <Slider
        label="Context length (T)"
        value={config.seqLen}
        min={4}
        max={9}
        step={1}
        onChange={(v) => onChange({ seqLen: v }, true)}
      />

      <Slider
        label="Hidden / cell units"
        value={config.hiddenSize}
        min={4}
        max={12}
        step={1}
        onChange={(v) => onChange({ hiddenSize: v }, true)}
      />

      <Slider
        label="Forget bias (b_f)"
        value={config.forgetBias}
        min={-1.5}
        max={2.0}
        step={0.25}
        formatValue={(v) => (v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2))}
        onChange={(v) => onChange({ forgetBias: v }, true)}
      />

      <Slider
        label="Learning rate (η)"
        value={config.learningRate}
        min={0.01}
        max={0.16}
        step={0.01}
        formatValue={(v) => v.toFixed(2)}
        onChange={(v) => onChange({ learningRate: v }, false)}
      />

      <Slider
        label="Batch size"
        value={config.batchSize}
        min={4}
        max={24}
        step={4}
        onChange={(v) => onChange({ batchSize: v }, false)}
      />

      {/* Gate legend */}
      <div className="grid grid-cols-2 gap-1.5 text-[10.5px] font-mono pt-1">
        <div className="flex items-center gap-1.5 text-rose-500">
          <span className="w-2.5 h-2.5 rounded-sm bg-rose-500 inline-block" /> f: forget
        </div>
        <div className="flex items-center gap-1.5 text-sky-500">
          <span className="w-2.5 h-2.5 rounded-sm bg-sky-500 inline-block" /> i: input
        </div>
        <div className="flex items-center gap-1.5 text-purple-500">
          <span className="w-2.5 h-2.5 rounded-sm bg-purple-500 inline-block" /> c̃: candidate
        </div>
        <div className="flex items-center gap-1.5 text-emerald-500">
          <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500 inline-block" /> o: output
        </div>
      </div>
    </div>
  );
};
