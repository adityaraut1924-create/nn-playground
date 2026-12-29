import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Slider } from '../components/Slider';
import { generateEchoCopyDataset } from '../datasets/sineWave';
import { LSTMCell } from '../engine/lstm/lstmCell';
import { MLPNetwork, type MLPSample } from '../engine/mlp/mlpNetwork';
import { RNNCell } from '../engine/rnn/rnnCell';
import { useSimulationStore } from '../store/simulationStore';
import { LossChart } from '../viz/LossChart';

interface ModelMetrics {
  loss: number[];
  acc: number[];
  gradRatio: number; // earliest / latest timestep grad norm (RNN vs LSTM)
  params: number;
}

const SEQ_LEN = 8;

export const ComparePage: React.FC = () => {
  const isDark = useSimulationStore((s) => s.isDark);

  const [isPlaying, setIsPlaying] = useState(false);
  const [epoch, setEpoch] = useState(0);
  const [learningRate, setLearningRate] = useState(0.03);
  const [seqLen, setSeqLen] = useState(SEQ_LEN);

  const [annMetrics, setAnnMetrics] = useState<ModelMetrics>({
    loss: [],
    acc: [],
    gradRatio: 1,
    params: 0,
  });
  const [rnnMetrics, setRnnMetrics] = useState<ModelMetrics>({
    loss: [],
    acc: [],
    gradRatio: 0,
    params: 0,
  });
  const [lstmMetrics, setLstmMetrics] = useState<ModelMetrics>({
    loss: [],
    acc: [],
    gradRatio: 0,
    params: 0,
  });

  const annRef = useRef<MLPNetwork | null>(null);
  const rnnRef = useRef<RNNCell | null>(null);
  const lstmRef = useRef<LSTMCell | null>(null);

  const dataset = useMemo(() => generateEchoCopyDataset(seqLen, 36), [seqLen]);
  const mlpDataset: MLPSample[] = useMemo(
    () =>
      dataset.samples.map((s) => ({
        input: s.input.map((v) => v[0]),
        target: [s.target[0][0]],
        label: s.label,
      })),
    [dataset],
  );

  const initModels = useCallback(() => {
    // All three engines share the exact same MSE loss & {-1, +1} targets for an apples-to-apples curve.
    const ann = new MLPNetwork({
      layerSizes: [seqLen, 8, 1],
      hiddenActivation: 'tanh',
      outputActivation: 'tanh',
      loss: 'mse',
      optimizer: 'adam',
      seed: 42,
    });
    const rnn = new RNNCell({
      inputSize: 1,
      hiddenSize: 6,
      outputSize: 1,
      activation: 'tanh',
      outputActivation: 'tanh',
      loss: 'mse',
      taskMode: 'many_to_one',
      optimizer: 'adam',
      recurrentInitScale: 0.55,
      seed: 42,
    });
    const lstm = new LSTMCell({
      inputSize: 1,
      hiddenSize: 6,
      outputSize: 1,
      outputActivation: 'tanh',
      loss: 'mse',
      taskMode: 'many_to_one',
      optimizer: 'adam',
      forgetBias: 1.0,
      seed: 42,
    });

    annRef.current = ann;
    rnnRef.current = rnn;
    lstmRef.current = lstm;

    setEpoch(0);
    setIsPlaying(false);
    setAnnMetrics({ loss: [], acc: [], gradRatio: 1, params: ann.getParameterCount() });
    setRnnMetrics({ loss: [], acc: [], gradRatio: 0, params: rnn.getParameterCount() });
    setLstmMetrics({ loss: [], acc: [], gradRatio: 0, params: lstm.getParameterCount() });
  }, [seqLen]);

  useEffect(() => {
    initModels();
  }, [initModels]);

  const stepEpoch = useCallback(() => {
    if (!annRef.current || !rnnRef.current || !lstmRef.current) return;

    const a = annRef.current.trainEpoch(mlpDataset, 12, learningRate);
    const r = rnnRef.current.trainEpoch(dataset.samples, 12, learningRate);
    const l = lstmRef.current.trainEpoch(dataset.samples, 12, learningRate);

    const rNorms = r.timestepGradNorms ?? [];
    const rRatio =
      rNorms.length >= 2 && rNorms[rNorms.length - 1] > 1e-8
        ? rNorms[0] / rNorms[rNorms.length - 1]
        : 0;

    const cNorms = l.cellGradNorms ?? [];
    const cRatio =
      cNorms.length >= 2 && cNorms[cNorms.length - 1] > 1e-8
        ? cNorms[0] / cNorms[cNorms.length - 1]
        : 0;

    setEpoch((e) => e + 1);
    setAnnMetrics((m) => ({
      ...m,
      loss: [...m.loss, a.avgLoss].slice(-150),
      acc: [...m.acc, a.accuracy * 100].slice(-150),
    }));
    setRnnMetrics((m) => ({
      ...m,
      loss: [...m.loss, r.avgLoss].slice(-150),
      acc: [...m.acc, r.accuracy * 100].slice(-150),
      gradRatio: rRatio,
    }));
    setLstmMetrics((m) => ({
      ...m,
      loss: [...m.loss, l.avgLoss].slice(-150),
      acc: [...m.acc, l.accuracy * 100].slice(-150),
      gradRatio: cRatio,
    }));
  }, [dataset.samples, learningRate, mlpDataset]);

  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(stepEpoch, 90);
    return () => window.clearInterval(id);
  }, [isPlaying, stepEpoch]);

  return (
    <div className="max-w-6xl mx-auto px-4 sm:px-6 py-6 space-y-5">
      <div className="space-y-1">
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
          Side-by-Side Architecture Comparison
        </h1>
        <p className="text-sm text-slate-600 dark:text-slate-300">
          All three hand-derived engines train simultaneously on the{' '}
          <strong>Long-Gap Echo Recall</strong> task (remember a bit from t=0 across T steps).
        </p>
      </div>

      {/* Synchronized Controls */}
      <div className="flex flex-wrap items-center gap-4 p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setIsPlaying((p) => !p)}
            className="px-4 py-2 rounded-lg text-sm font-semibold text-white bg-sky-600 hover:bg-sky-500 transition-colors"
          >
            {isPlaying ? 'Pause All' : 'Run All'}
          </button>
          <button
            type="button"
            onClick={stepEpoch}
            className="px-3 py-2 rounded-lg text-sm font-semibold bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 border border-slate-200 dark:border-slate-700"
          >
            +1 Epoch
          </button>
          <button
            type="button"
            onClick={initModels}
            className="px-3 py-2 rounded-lg text-sm font-medium bg-slate-100 hover:bg-rose-100 dark:bg-slate-800 dark:hover:bg-rose-950/60 border border-slate-200 dark:border-slate-700"
          >
            Reset
          </button>
        </div>

        <div className="w-36">
          <Slider
            label="Sequence gap (T)"
            value={seqLen}
            min={5}
            max={12}
            step={1}
            onChange={setSeqLen}
          />
        </div>

        <div className="w-36">
          <Slider
            label="Learning rate (η)"
            value={learningRate}
            min={0.005}
            max={0.1}
            step={0.005}
            formatValue={(v) => v.toFixed(3)}
            onChange={setLearningRate}
          />
        </div>

        <div className="ml-auto px-3 py-1.5 rounded-lg bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 font-mono text-sm font-bold">
          Epoch {epoch}
        </div>
      </div>

      {/* Synchronized Charts */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark">
          <LossChart
            title="Synchronized Training Loss"
            height={220}
            isDark={isDark}
            series={[
              { label: 'ANN (MLP)', data: annMetrics.loss, color: '#0ea5e9' },
              { label: 'RNN (BPTT)', data: rnnMetrics.loss, color: '#f97316' },
              { label: 'LSTM (Gates)', data: lstmMetrics.loss, color: '#10b981' },
            ]}
          />
        </div>
        <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark">
          <LossChart
            title="Synchronized Accuracy (%)"
            height={220}
            yMin={0}
            yMax={100}
            isDark={isDark}
            series={[
              { label: 'ANN (MLP)', data: annMetrics.acc, color: '#0ea5e9' },
              { label: 'RNN (BPTT)', data: rnnMetrics.acc, color: '#f97316' },
              { label: 'LSTM (Gates)', data: lstmMetrics.acc, color: '#10b981' },
            ]}
          />
        </div>
      </div>

      {/* Architecture Scorecards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {[
          {
            title: 'ANN / MLP (Flattened)',
            accent: 'border-sky-500/40',
            text: 'text-sky-600 dark:text-sky-400',
            metrics: annMetrics,
            note: 'Sees all T inputs simultaneously with dedicated weights — no sequential sharing or BPTT.',
            gradLabel: 'Direct path (no BPTT)',
          },
          {
            title: 'Vanilla RNN',
            accent: 'border-orange-500/40',
            text: 'text-orange-600 dark:text-orange-400',
            metrics: rnnMetrics,
            note: 'Repeated multiplication by W_hh shrinks gradients reaching t=0 as gap T grows.',
            gradLabel: `t=0 / t=${seqLen - 1} grad ratio: ${(rnnMetrics.gradRatio * 100).toFixed(2)}%`,
          },
          {
            title: 'LSTM (4-Gate Cell)',
            accent: 'border-emerald-500/40',
            text: 'text-emerald-600 dark:text-emerald-400',
            metrics: lstmMetrics,
            note: 'Additive cell-state conveyor preserves gradient signal all the way back to t=0.',
            gradLabel: `c_0 / c_${seqLen - 1} grad ratio: ${(lstmMetrics.gradRatio * 100).toFixed(2)}%`,
          },
        ].map((card) => {
          const latestLoss = card.metrics.loss[card.metrics.loss.length - 1];
          const latestAcc = card.metrics.acc[card.metrics.acc.length - 1];
          return (
            <div
              key={card.title}
              className={`p-5 rounded-xl bg-white dark:bg-slate-900 border-2 ${card.accent} space-y-3`}
            >
              <div className="flex items-center justify-between">
                <h3 className={`font-bold text-base ${card.text}`}>{card.title}</h3>
                <span className="text-[11px] font-mono text-slate-400">
                  {card.metrics.params} params
                </span>
              </div>
              <div className="grid grid-cols-2 gap-2 font-mono">
                <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                  <div className="text-[10px] uppercase text-slate-400">Loss</div>
                  <div className="text-lg font-bold">
                    {latestLoss !== undefined ? latestLoss.toFixed(3) : '—'}
                  </div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                  <div className="text-[10px] uppercase text-slate-400">Accuracy</div>
                  <div className="text-lg font-bold">
                    {latestAcc !== undefined ? `${latestAcc.toFixed(0)}%` : '—'}
                  </div>
                </div>
              </div>
              <div className="text-xs font-mono font-semibold text-slate-700 dark:text-slate-200">
                {card.gradLabel}
              </div>
              <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
                {card.note}
              </p>
            </div>
          );
        })}
      </div>
    </div>
  );
};
