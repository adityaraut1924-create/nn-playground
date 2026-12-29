import React from 'react';
import { Slider } from '../../components/Slider';
import { Tabs } from '../../components/Tabs';
import type { ActivationName } from '../../engine/types';
import type { ControlPanelProps } from '../registry';

export interface AnnConfig {
  hiddenLayers: number;
  neuronsPerLayer: number;
  activation: ActivationName;
  learningRate: number;
  batchSize: number;
}

export const AnnControlPanel: React.FC<ControlPanelProps<AnnConfig>> = ({
  config,
  onChange,
  parameterCount,
  activeDatasetId,
  onDatasetChange,
}) => {
  const isMnist = activeDatasetId === 'mnist';
  const archLabel = isMnist
    ? '784 → 128 → 64 → 32 → 10'
    : `2 → ${Array.from({ length: config.hiddenLayers }, () => config.neuronsPerLayer).join(' → ')} → 1`;

  return (
    <div className="space-y-4">
      <div className="space-y-1.5">
        <span className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
          Dataset
        </span>
        <div className="grid grid-cols-2 gap-1.5">
          {[
            { id: 'xor', label: 'XOR' },
            { id: 'moons', label: 'Moons' },
            { id: 'spiral', label: 'Spirals' },
            { id: 'mnist', label: 'MNIST 0–9' },
          ].map((d) => (
            <button
              key={d.id}
              type="button"
              onClick={() => onDatasetChange(d.id)}
              className={`px-2.5 py-2 rounded-lg text-xs font-semibold border transition-colors ${
                activeDatasetId === d.id
                  ? 'bg-sky-600 text-white border-sky-600'
                  : 'bg-slate-50 dark:bg-slate-800 text-slate-700 dark:text-slate-200 border-slate-200 dark:border-slate-700 hover:border-sky-400'
              }`}
            >
              {d.label}
            </button>
          ))}
        </div>
      </div>

      {/* Live topology badge */}
      <div className="px-3 py-2 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
        <div className="text-[10.5px] uppercase tracking-wide font-semibold text-slate-400">
          Topology
        </div>
        <div className="font-mono text-xs font-bold text-slate-800 dark:text-slate-100 mt-0.5">
          {archLabel}
        </div>
        <div className="text-[10.5px] font-mono text-slate-500 dark:text-slate-400 mt-0.5">
          {parameterCount.toLocaleString()} trainable parameters
        </div>
      </div>

      {!isMnist && (
        <>
          <Slider
            label="Hidden layers"
            value={config.hiddenLayers}
            min={1}
            max={4}
            step={1}
            onChange={(v) => onChange({ hiddenLayers: v }, true)}
          />
          <Slider
            label="Neurons per layer"
            value={config.neuronsPerLayer}
            min={2}
            max={8}
            step={1}
            onChange={(v) => onChange({ neuronsPerLayer: v }, true)}
          />
        </>
      )}

      {isMnist && (
        <p className="text-[11.5px] text-amber-700 dark:text-amber-300 bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-800/70 rounded-lg px-2.5 py-2">
          MNIST mode uses the full 784→128→64→32→10 MLP on bundled 28×28 digits. Layers are summarized visually on the canvas.
        </p>
      )}

      <div className="space-y-1.5">
        <span className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
          Hidden Activation
        </span>
        <Tabs<ActivationName>
          options={[
            { id: 'tanh', label: 'tanh' },
            { id: 'sigmoid', label: 'sigmoid' },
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
        max={0.2}
        step={0.005}
        formatValue={(v) => v.toFixed(3)}
        onChange={(v) => onChange({ learningRate: v }, false)}
      />

      <Slider
        label="Batch size"
        value={config.batchSize}
        min={4}
        max={40}
        step={4}
        onChange={(v) => onChange({ batchSize: v }, false)}
      />
    </div>
  );
};
