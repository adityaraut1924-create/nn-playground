import React from 'react';
import { Slider } from '../../components/Slider';
import { Tabs } from '../../components/Tabs';
import type { ActivationName } from '../../engine/types';
import type { ControlPanelProps } from '../registry';

export interface RnnConfig {
  hiddenSize: number;
  seqLen: number;
  activation: ActivationName;
  recurrentInitScale: number;
  learningRate: number;
  batchSize: number;
}

export const RnnControlPanel: React.FC<ControlPanelProps<RnnConfig>> = ({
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
          Sequence Task
        </span>
        <div className="grid grid-cols-2 gap-1.5">
          {[
            { id: 'sine', label: 'Sine Wave' },
            { id: 'copy', label: 'Echo Recall' },
          ].map((d) => (
            <button
              key={d.id}
              type="button"
              onClick={() => onDatasetChange(d.id)}
              className={`px-2.5 py-2 rounded-lg text-xs font-semibold border transition-colors ${
                activeDatasetId === d.id
                  ? 'bg-orange-600 text-white border-orange-600'
                  : 'bg-slate-50 dark:bg-slate-800 text-slate-700 dark:text-slate-200 border-slate-200 dark:border-slate-700 hover:border-orange-400'
              }`}
            >
              {d.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-3 py-2 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
        <div className="text-[10.5px] uppercase tracking-wide font-semibold text-slate-400">
          Unrolled Cell
        </div>
        <div className="font-mono text-xs font-bold text-slate-800 dark:text-slate-100 mt-0.5">
          x_t(1) → h_t({config.hiddenSize}) × {config.seqLen} steps → ŷ
        </div>
        <div className="text-[10.5px] font-mono text-slate-500 dark:text-slate-400 mt-0.5">
          {parameterCount.toLocaleString()} shared parameters
        </div>
      </div>

      <Slider
        label="Sequence length (T)"
        value={config.seqLen}
        min={4}
        max={12}
        step={1}
        onChange={(v) => onChange({ seqLen: v }, true)}
      />

      <Slider
        label="Hidden units"
        value={config.hiddenSize}
        min={3}
        max={12}
        step={1}
        onChange={(v) => onChange({ hiddenSize: v }, true)}
      />

      <Slider
        label="W_hh init scale"
        value={config.recurrentInitScale}
        min={0.25}
        max={1.3}
        step={0.05}
        formatValue={(v) => v.toFixed(2)}
        onChange={(v) => onChange({ recurrentInitScale: v }, true)}
      />

      <div className="space-y-1.5">
        <span className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
          Cell Activation
        </span>
        <Tabs<ActivationName>
          options={[
            { id: 'tanh', label: 'tanh' },
            { id: 'relu', label: 'ReLU' },
          ]}
          value={config.activation}
          onChange={(v) => onChange({ activation: v }, true)}
        />
      </div>

      <Slider
        label="Learning rate (η)"
        value={config.learningRate}
        min={0.005}
        max={0.12}
        step={0.005}
        formatValue={(v) => v.toFixed(3)}
        onChange={(v) => onChange({ learningRate: v }, false)}
      />

      <Slider
        label="Batch size"
        value={config.batchSize}
        min={4}
        max={32}
        step={4}
        onChange={(v) => onChange({ batchSize: v }, false)}
      />

      <p className="text-[11px] text-orange-700 dark:text-orange-300 bg-orange-50 dark:bg-orange-950/40 border border-orange-200 dark:border-orange-800/70 rounded-lg px-2.5 py-2 leading-snug">
        Tip: lower <span className="font-mono">W_hh init scale</span> to ~0.4 and raise <span className="font-mono">T</span> to 10+ on Echo Recall to watch the orange BPTT gradient bar vanish!
      </p>
    </div>
  );
};
