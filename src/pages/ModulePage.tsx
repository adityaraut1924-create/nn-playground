import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { ConceptAccordion } from '../components/ConceptAccordion';
import { PlayControls } from '../components/PlayControls';
import { StepExplainer } from '../components/StepExplainer';
import { buildCharCorpusDataset, formatCharLabel, type CorpusId } from '../datasets/charCorpus';
import { getMnistMLPSamples } from '../datasets/mnistSubset';
import { getSequenceDataset, type SequenceTaskId } from '../datasets/sineWave';
import { getToy2DDataset, type Toy2DDatasetId } from '../datasets/xorMoons';
import type { MLPNetwork, MLPSample } from '../engine/mlp/mlpNetwork';
import { RNNCell, type SequenceSample } from '../engine/rnn/rnnCell';
import type { NetworkEngine, StepTrace } from '../engine/types';
import { getModuleById } from '../modules';
import { buildAnnLayerSizes, type AnnConfig } from '../modules/ann';
import { DigitDrawer } from '../modules/ann/DigitDrawer';
import type { LstmConfig } from '../modules/lstm';
import type { RnnConfig } from '../modules/rnn';
import { getActiveStep, useSimulationStore } from '../store/simulationStore';
import { DecisionBoundary } from '../viz/DecisionBoundary';
import { GateAnimation } from '../viz/GateAnimation';
import { LossChart } from '../viz/LossChart';
import { NetworkCanvas, type InspectedNeuron } from '../viz/NetworkCanvas';
import { WeightHeatmap } from '../viz/WeightHeatmap';

export const ModulePage: React.FC = () => {
  const { moduleId = 'ann' } = useParams<{ moduleId: string }>();
  const descriptor = getModuleById(moduleId);

  const isDark = useSimulationStore((s) => s.isDark);
  const isPlaying = useSimulationStore((s) => s.isPlaying);
  const timeScale = useSimulationStore((s) => s.timeScale);
  const speed = useSimulationStore((s) => s.speed);
  const epoch = useSimulationStore((s) => s.epoch);
  const lossHistory = useSimulationStore((s) => s.lossHistory);
  const accuracyHistory = useSimulationStore((s) => s.accuracyHistory);
  const sampleTrace = useSimulationStore((s) => s.sampleTrace);
  const activeStepIndex = useSimulationStore((s) => s.activeStepIndex);
  const logs = useSimulationStore((s) => s.logs);
  const rnnReferenceLoss = useSimulationStore((s) => s.rnnReferenceLoss);

  const setPlaying = useSimulationStore((s) => s.setPlaying);
  const setTimeScale = useSimulationStore((s) => s.setTimeScale);
  const setSpeed = useSimulationStore((s) => s.setSpeed);
  const recordEpoch = useSimulationStore((s) => s.recordEpoch);
  const setSampleTrace = useSimulationStore((s) => s.setSampleTrace);
  const setActiveStepIndex = useSimulationStore((s) => s.setActiveStepIndex);
  const advanceStep = useSimulationStore((s) => s.advanceStep);
  const addLog = useSimulationStore((s) => s.addLog);
  const setRnnReferenceLoss = useSimulationStore((s) => s.setRnnReferenceLoss);
  const resetSimulation = useSimulationStore((s) => s.resetSimulation);

  // Module-local configuration & dataset id
  const [config, setConfig] = useState<Record<string, unknown>>(
    () => (descriptor?.defaultConfig as Record<string, unknown>) ?? {},
  );
  const [datasetId, setDatasetId] = useState<string>(
    () => descriptor?.datasets[0]?.id ?? 'xor',
  );
  const [boundaryVersion, setBoundaryVersion] = useState(0);
  const [inspectedNeuron, setInspectedNeuron] = useState<InspectedNeuron | null>(null);
  const [digitProbs, setDigitProbs] = useState<number[] | null>(null);
  const [lastWavePreds, setLastWavePreds] = useState<number[]>([]);
  const [lastCharProbs, setLastCharProbs] = useState<Array<{ ch: string; prob: number }>>([]);
  const [rnnBaselineLabel, setRnnBaselineLabel] = useState<string>('RNN (last run)');
  const [stepNeuronCursor, setStepNeuronCursor] = useState<number | null>(null);

  const engineRef = useRef<NetworkEngine | null>(null);

  // Sync defaults when switching rooms
  useEffect(() => {
    if (!descriptor) return;
    setConfig({ ...(descriptor.defaultConfig as Record<string, unknown>) });
    setDatasetId(descriptor.datasets[0]?.id ?? '');
    setInspectedNeuron(null);
    setDigitProbs(null);
    setLastWavePreds([]);
    setLastCharProbs([]);
  }, [descriptor?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // Build dataset memoized for the current module + datasetId + seqLen
  const seqLenVal = Number((config as { seqLen?: number }).seqLen ?? 8);

  const ann2DData = useMemo(() => {
    if (moduleId !== 'ann' || datasetId === 'mnist') return null;
    return getToy2DDataset(datasetId as Toy2DDatasetId);
  }, [moduleId, datasetId]);

  const mnistSamples = useMemo(() => {
    if (moduleId !== 'ann' || datasetId !== 'mnist') return null;
    return getMnistMLPSamples();
  }, [moduleId, datasetId]);

  const seqData = useMemo(() => {
    if (moduleId !== 'rnn') return null;
    return getSequenceDataset(datasetId as SequenceTaskId, seqLenVal);
  }, [moduleId, datasetId, seqLenVal]);

  const charData = useMemo(() => {
    if (moduleId !== 'lstm') return null;
    return buildCharCorpusDataset((datasetId as CorpusId) || 'twinkle', seqLenVal);
  }, [moduleId, datasetId, seqLenVal]);

  const activeDatasetSamples = useMemo(() => {
    if (moduleId === 'ann') {
      return datasetId === 'mnist' ? mnistSamples ?? [] : ann2DData?.samples ?? [];
    }
    if (moduleId === 'rnn') return seqData?.samples ?? [];
    if (moduleId === 'lstm') return charData?.samples ?? [];
    return [];
  }, [moduleId, datasetId, mnistSamples, ann2DData, seqData, charData]);

  // Helper to construct fresh engine and seed initial trace
  const rebuildEngine = useCallback(
    (cfg: Record<string, unknown>, dsId: string) => {
      if (!descriptor) return;
      const eng = descriptor.engineFactory(cfg, dsId);
      engineRef.current = eng;
      resetSimulation(
        `${descriptor.shortTitle} initialized (${eng.getParameterCount().toLocaleString()} params). Ready to train or step!`,
      );
      setBoundaryVersion((v) => v + 1);
      setInspectedNeuron(null);
      setStepNeuronCursor(null);
      setDigitProbs(null);

      // Seed initial trace immediately so canvas is alive before pressing Play
      let firstSample: MLPSample | SequenceSample | undefined;
      if (descriptor.id === 'ann') {
        firstSample =
          dsId === 'mnist'
            ? getMnistMLPSamples()[0]
            : getToy2DDataset(dsId as Toy2DDatasetId).samples[0];
      } else if (descriptor.id === 'rnn') {
        const len = Number((cfg as { seqLen?: number }).seqLen ?? 8);
        firstSample = getSequenceDataset(dsId as SequenceTaskId, len).samples[0];
      } else if (descriptor.id === 'lstm') {
        const len = Number((cfg as { seqLen?: number }).seqLen ?? 6);
        firstSample = buildCharCorpusDataset((dsId as CorpusId) || 'twinkle', len).samples[0];
      }

      if (firstSample) {
        const lr = Number((cfg as { learningRate?: number }).learningRate ?? 0.05);
        const trace = eng.traceSample(firstSample.input, firstSample.target, lr);
        trace.inputLabel = firstSample.label;
        setSampleTrace(trace, true);
      }
    },
    [descriptor, resetSimulation, setSampleTrace],
  );

  // Rebuild engine when module, datasetId, or reset-triggering config changes
  const resetSignature = useMemo(() => {
    if (moduleId === 'ann') {
      const c = config as Partial<AnnConfig>;
      return `ann-${datasetId}-${c.hiddenLayers}-${c.neuronsPerLayer}-${c.activation}`;
    }
    if (moduleId === 'rnn') {
      const c = config as Partial<RnnConfig>;
      return `rnn-${datasetId}-${c.hiddenSize}-${c.seqLen}-${c.activation}-${c.recurrentInitScale}`;
    }
    if (moduleId === 'lstm') {
      const c = config as Partial<LstmConfig>;
      return `lstm-${datasetId}-${c.hiddenSize}-${c.seqLen}-${c.forgetBias}`;
    }
    return `${moduleId}-${datasetId}`;
  }, [moduleId, datasetId, config]);

  useEffect(() => {
    if (!descriptor) return;
    rebuildEngine(config, datasetId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resetSignature]);

  const handleConfigChange = useCallback((patch: Record<string, unknown>) => {
    setConfig((prev) => ({ ...prev, ...patch }));
  }, []);

  const runOneEpoch = useCallback(() => {
    const eng = engineRef.current;
    if (!eng || activeDatasetSamples.length === 0) return;

    const lr = Number((config as { learningRate?: number }).learningRate ?? 0.05);
    const bs = Number((config as { batchSize?: number }).batchSize ?? 16);
    const summary = eng.trainEpoch(activeDatasetSamples, bs, lr);

    recordEpoch(summary.epoch, summary.avgLoss, summary.accuracy, summary.sampleTrace);
    setBoundaryVersion((v) => v + 1);

    if (moduleId === 'rnn') {
      const latestHistory = useSimulationStore.getState().lossHistory;
      setRnnReferenceLoss(latestHistory);

      if (seqData?.waveform && seqData.id === 'sine') {
        const rnn = eng as RNNCell;
        const preds: number[] = [];
        for (let i = 0; i + seqData.seqLen < seqData.waveform.length; i++) {
          const win = seqData.waveform
            .slice(i, i + seqData.seqLen)
            .map((val) => [val]);
          const out = rnn.forward(win);
          preds.push(out[out.length - 1]?.[0] ?? 0);
        }
        setLastWavePreds(preds);
      }
    }

    if (moduleId === 'lstm' && charData) {
      const probs = summary.sampleTrace.prediction;
      const ranked = probs
        .map((prob, idx) => ({ ch: formatCharLabel(charData.vocab[idx] ?? '?'), prob }))
        .sort((a, b) => b.prob - a.prob)
        .slice(0, 5);
      setLastCharProbs(ranked);
    }
  }, [activeDatasetSamples, charData, config, moduleId, recordEpoch, seqData, setRnnReferenceLoss]);

  const handleStep = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;

    if (timeScale === 'epoch') {
      setStepNeuronCursor(null);
      runOneEpoch();
      return;
    }

    // In Neuron or Pass mode, step through the current sampleTrace; wrap triggers a fresh epoch trace
    if (!sampleTrace || sampleTrace.steps.length === 0) {
      setStepNeuronCursor(null);
      runOneEpoch();
      return;
    }

    // In Neuron mode for feedforward networks, walk through each neuron inside dense/output layers
    if (timeScale === 'neuron' && descriptor?.visualizerKind === 'feedforward') {
      const currStep = getActiveStep(sampleTrace, activeStepIndex);
      const countInLayer = Math.min(8, currStep?.activations?.length ?? 0);
      if (
        currStep &&
        (currStep.layerType === 'dense' || currStep.layerType === 'output') &&
        currStep.phase !== 'update' &&
        countInLayer > 1
      ) {
        const nextNeuron = stepNeuronCursor === null ? 0 : stepNeuronCursor + 1;
        if (nextNeuron < countInLayer) {
          setStepNeuronCursor(nextNeuron);
          setInspectedNeuron({
            layerIndex: currStep.stepIndex ?? 0,
            neuronIndex: nextNeuron,
            label: `${currStep.label ?? 'Layer'} · Neuron ${nextNeuron}`,
            z: currStep.preActivations?.[nextNeuron],
            a: currStep.activations?.[nextNeuron],
            bias: currStep.biases?.[nextNeuron],
            grad: currStep.gradients?.[nextNeuron],
          });
          return;
        }
      }
      setStepNeuronCursor(null);
      setInspectedNeuron(null);
    }

    const wrapped = advanceStep();
    if (wrapped) {
      runOneEpoch();
    }
  }, [
    activeStepIndex,
    advanceStep,
    descriptor?.visualizerKind,
    runOneEpoch,
    sampleTrace,
    stepNeuronCursor,
    timeScale,
  ]);

  const handleRunRnnBaseline = useCallback(() => {
    if (moduleId !== 'lstm' || !charData) return;
    const c = config as Partial<LstmConfig>;
    const lr = Number(c.learningRate ?? 0.06);
    const bs = Number(c.batchSize ?? 8);
    const hiddenSize = Number(c.hiddenSize ?? 8);
    const epochsToRun = Math.max(40, Math.min(120, epoch || 40));

    const baselineRnn = new RNNCell({
      inputSize: charData.vocab.length,
      hiddenSize,
      outputSize: charData.vocab.length,
      activation: 'tanh',
      outputActivation: 'softmax',
      loss: 'cross_entropy',
      taskMode: 'many_to_one',
      optimizer: 'adam',
      recurrentInitScale: 0.55,
      seed: 202,
    });

    const losses: number[] = [];
    for (let i = 0; i < epochsToRun; i++) {
      const s = baselineRnn.trainEpoch(charData.samples, bs, lr);
      losses.push(s.avgLoss);
    }
    setRnnReferenceLoss(losses);
    setRnnBaselineLabel(`Vanilla RNN (${charData.name})`);
    addLog(
      epoch,
      `Ran ${epochsToRun}-epoch Vanilla RNN baseline on "${charData.name}" for loss overlay (final loss ${losses[losses.length - 1]?.toFixed(3) ?? '—'}).`,
      'info',
    );
  }, [addLog, charData, config, epoch, moduleId, setRnnReferenceLoss]);

  const handleReplay = useCallback(() => {
    if (!sampleTrace) return;
    setStepNeuronCursor(null);
    setInspectedNeuron(null);
    setPlaying(true);
    setTimeScale('pass');
    setActiveStepIndex(0);
    addLog(epoch, 'Replaying last epoch sample in Pass mode.', 'forward');
  }, [addLog, epoch, sampleTrace, setActiveStepIndex, setPlaying, setTimeScale]);

  const handleReset = useCallback(() => {
    rebuildEngine(config, datasetId);
  }, [config, datasetId, rebuildEngine]);

  const handleDigitPredict = useCallback(
    (pixels: number[]) => {
      const eng = engineRef.current as MLPNetwork | null;
      if (!eng || moduleId !== 'ann' || datasetId !== 'mnist') return;
      const lr = Number((config as { learningRate?: number }).learningRate ?? 0.05);
      const dummyTarget = new Array<number>(10).fill(0);
      const trace = eng.traceSample(pixels, dummyTarget, lr);
      const best = trace.prediction.indexOf(Math.max(...trace.prediction));
      trace.inputLabel = `Drawn digit → pred ${best}`;
      setDigitProbs(trace.prediction);
      setSampleTrace(trace, true);
      setTimeScale('pass');
      setPlaying(false);
      addLog(epoch, `Ran 784→128→64→32→10 forward pass on drawing (pred ${best}).`, 'forward');
    },
    [addLog, config, datasetId, epoch, moduleId, setPlaying, setSampleTrace, setTimeScale],
  );

  // Playback loop (different pacing for Epoch vs Pass/Neuron mode!)
  useEffect(() => {
    if (!isPlaying) return;
    const intervalMs =
      timeScale === 'epoch'
        ? Math.max(45, 360 - speed * 31)
        : timeScale === 'pass'
          ? Math.max(260, 1050 - speed * 78)
          : Math.max(520, 1450 - speed * 90);

    const id = window.setInterval(() => {
      if (timeScale === 'epoch') {
        const epochsPerTick = speed >= 9 ? 3 : speed >= 7 ? 2 : 1;
        for (let i = 0; i < epochsPerTick; i++) {
          runOneEpoch();
        }
      } else {
        handleStep();
      }
    }, intervalMs);

    return () => window.clearInterval(id);
  }, [isPlaying, timeScale, speed, runOneEpoch, handleStep]);

  // Keyboard shortcuts: Space = Play/Pause, ArrowRight = Step
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        setPlaying(!useSimulationStore.getState().isPlaying);
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        handleStep();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleStep, setPlaying]);

  const predict2D = useCallback((x: number[]) => {
    const eng = engineRef.current as MLPNetwork | null;
    if (!eng || typeof eng.predict !== 'function') return 0.5;
    return eng.predict(x)[0] ?? 0.5;
  }, []);

  // Input labels for RNN/LSTM visualizers (placed before early return to obey Rules of Hooks)
  const seqInputLabels = useMemo(() => {
    if (moduleId === 'lstm' && charData && sampleTrace) {
      const seq = sampleTrace.input as number[][];
      return seq.map((oneHot) => {
        const idx = oneHot.indexOf(1);
        return idx >= 0 ? formatCharLabel(charData.vocab[idx]) : '?';
      });
    }
    if (moduleId === 'rnn' && sampleTrace) {
      const seq = sampleTrace.input as number[][];
      return seq.map((v) => (v[0] ?? 0).toFixed(2));
    }
    return undefined;
  }, [charData, moduleId, sampleTrace]);

  const seqTargetLabel = useMemo(() => {
    if (moduleId === 'lstm' && charData && sampleTrace?.prediction?.length) {
      const idx = sampleTrace.prediction.indexOf(Math.max(...sampleTrace.prediction));
      return `ŷ="${formatCharLabel(charData.vocab[idx] ?? '?')}"`;
    }
    return undefined;
  }, [charData, moduleId, sampleTrace]);

  if (!descriptor) {
    return (
      <div className="max-w-xl mx-auto px-6 py-20 text-center space-y-4">
        <h2 className="text-2xl font-bold">Module not found</h2>
        <Link to="/" className="text-sky-500 hover:underline">
          ← Back to Playground Home
        </Link>
      </div>
    );
  }

  const rawActiveStep: StepTrace | null = getActiveStep(sampleTrace, activeStepIndex);
  const activeStep: StepTrace | null = (() => {
    if (
      !rawActiveStep ||
      timeScale !== 'neuron' ||
      stepNeuronCursor === null ||
      descriptor.visualizerKind !== 'feedforward' ||
      rawActiveStep.phase === 'update'
    ) {
      return rawActiveStep;
    }
    const j = stepNeuronCursor;
    const zVal = rawActiveStep.preActivations?.[j] ?? 0;
    const aVal = rawActiveStep.activations?.[j] ?? 0;
    const bVal = rawActiveStep.biases?.[j] ?? 0;
    const gVal = rawActiveStep.gradients?.[j];
    const rowW = rawActiveStep.weights?.[j] ?? [];
    const inVals = rawActiveStep.inputs ?? [];
    const lIdx = rawActiveStep.stepIndex ?? 1;

    if (rawActiveStep.phase === 'backward') {
      return {
        ...rawActiveStep,
        label: `${rawActiveStep.label ?? 'Layer'} · Neuron ${j}`,
        narration: `Neuron ${j} receives error signal δ_${j} = ${(gVal ?? 0).toFixed(4)} and scales its incoming weight gradients ∂L/∂W_${j} = δ_${j} · x.`,
        formula: `\\delta_{${j}}^{(${lIdx})} = ${(gVal ?? 0).toFixed(4)}, \\quad \\frac{\\partial \\mathcal{L}}{\\partial w_{${j},i}^{(${lIdx})}} = \\delta_{${j}}^{(${lIdx})} \\cdot a_i^{(${lIdx - 1})}`,
      };
    }

    const terms = inVals
      .slice(0, 3)
      .map((x, i) => `(${(rowW[i] ?? 0).toFixed(2)})(${x.toFixed(2)})`)
      .join(' + ');
    const more = inVals.length > 3 ? ' + \\dots' : '';
    const actSym =
      rawActiveStep.activation === 'relu'
        ? '\\text{ReLU}'
        : rawActiveStep.activation === 'sigmoid'
          ? '\\sigma'
          : rawActiveStep.activation === 'softmax'
            ? '\\text{softmax}'
            : '\\tanh';
    return {
      ...rawActiveStep,
      label: `${rawActiveStep.label ?? 'Layer'} · Neuron ${j}`,
      narration: `Neuron ${j} computes its dot product z_${j} = ${zVal.toFixed(3)} (bias ${bVal.toFixed(2)}), then activates to a_${j} = ${aVal.toFixed(3)}.`,
      formula: `z_{${j}}^{(${lIdx})} = ${terms}${more} + ${bVal.toFixed(2)} = ${zVal.toFixed(3)}, \\quad a_{${j}}^{(${lIdx})} = ${actSym}(z_{${j}}) = ${aVal.toFixed(3)}`,
    };
  })();
  const snapshots = engineRef.current?.getSnapshots() ?? [];
  const paramCount = engineRef.current?.getParameterCount() ?? 0;
  const annLayerSizes =
    moduleId === 'ann'
      ? buildAnnLayerSizes(config as unknown as AnnConfig, datasetId)
      : [2, 4, 1];

  const lossSeries =
    moduleId === 'lstm' && rnnReferenceLoss.length > 1
      ? [
          { label: 'LSTM', data: lossHistory, color: '#10b981', fill: true },
          {
            label: rnnBaselineLabel,
            data: rnnReferenceLoss.slice(0, Math.max(lossHistory.length, 40)),
            color: '#f97316',
            dashed: true,
          },
        ]
      : [
          {
            label: 'Loss',
            data: lossHistory,
            color:
              moduleId === 'rnn' ? '#f97316' : moduleId === 'lstm' ? '#10b981' : '#0ea5e9',
            fill: true,
          },
        ];

  const ControlPanelComponent = descriptor.ControlPanel;

  return (
    <div className="max-w-[1600px] mx-auto px-3 sm:px-5 py-4 space-y-3">
      {/* Header + Concept Accordion */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl sm:text-2xl font-extrabold tracking-tight text-slate-900 dark:text-white">
            {descriptor.title}
          </h1>
          <p className="text-xs sm:text-sm text-slate-500 dark:text-slate-400">
            {descriptor.subtitle}
          </p>
        </div>
        <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 hidden sm:flex items-center gap-2">
          <kbd className="px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-800 border border-slate-300 dark:border-slate-700">
            Space
          </kbd>{' '}
          Play/Pause
          <kbd className="px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-800 border border-slate-300 dark:border-slate-700 ml-2">
            →
          </kbd>{' '}
          Step
        </div>
      </div>

      <ConceptAccordion
        title={descriptor.concept.title}
        summary={descriptor.concept.summary}
        bullets={descriptor.concept.bullets}
        formula={descriptor.concept.formula}
      />

      {/* Shared transport controls */}
      <PlayControls
        isPlaying={isPlaying}
        onTogglePlay={() => setPlaying(!isPlaying)}
        onStep={handleStep}
        onReset={handleReset}
        onReplaySample={handleReplay}
        timeScale={timeScale}
        onTimeScaleChange={(mode) => {
          setTimeScale(mode);
          if (mode !== 'neuron') {
            setStepNeuronCursor(null);
            setInspectedNeuron(null);
          }
        }}
        speed={speed}
        onSpeedChange={setSpeed}
        epoch={epoch}
        canReplay={Boolean(sampleTrace)}
      />

      {/* Three-pane module layout */}
      <div className="grid grid-cols-1 lg:grid-cols-[270px_minmax(0,1fr)_310px] gap-4 items-start">
        {/* LEFT PANE: Controls + Blurb */}
        <aside className="space-y-3">
          <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark space-y-4">
            <ControlPanelComponent
              config={config}
              onChange={(patch) => handleConfigChange(patch)}
              parameterCount={paramCount}
              activeDatasetId={datasetId}
              onDatasetChange={(dsId) => {
                setDatasetId(dsId);
                setDigitProbs(null);
              }}
            />
          </div>

          {moduleId === 'ann' && datasetId === 'mnist' && (
            <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark">
              <DigitDrawer
                onPredict={handleDigitPredict}
                onClear={() => setDigitProbs(null)}
                predictionProbs={digitProbs}
              />
            </div>
          )}

          <div className="p-3.5 rounded-xl bg-sky-50/80 dark:bg-sky-950/30 border border-sky-200/80 dark:border-sky-900/70 text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
            <div className="font-bold text-sky-700 dark:text-sky-400 uppercase tracking-wide text-[10.5px] mb-1">
              What you&apos;re about to see
            </div>
            {descriptor.whatYoullSee}
          </div>
        </aside>

        {/* CENTER PANE: Animated Network Canvas + StepExplainer */}
        <section className="flex flex-col gap-3 min-w-0">
          <div className="relative h-[430px] sm:h-[470px] rounded-xl overflow-hidden bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark">
            {descriptor.visualizerKind === 'feedforward' ? (
              <NetworkCanvas
                layerSizes={annLayerSizes}
                snapshots={snapshots}
                sampleTrace={sampleTrace}
                activeStep={activeStep}
                activeStepIndex={activeStepIndex}
                timeScale={timeScale}
                isPlaying={isPlaying}
                speed={speed}
                isDark={isDark}
                selectedLayerIndex={inspectedNeuron?.layerIndex ?? null}
                selectedNeuronIndex={inspectedNeuron?.neuronIndex ?? null}
                onInspectNeuron={setInspectedNeuron}
              />
            ) : (
              <GateAnimation
                mode={descriptor.visualizerKind === 'sequence-lstm' ? 'lstm' : 'rnn'}
                seqLen={seqLenVal}
                sampleTrace={sampleTrace}
                activeStep={activeStep}
                activeStepIndex={activeStepIndex}
                timeScale={timeScale}
                isPlaying={isPlaying}
                speed={speed}
                isDark={isDark}
                inputLabels={seqInputLabels}
                targetLabel={seqTargetLabel}
              />
            )}

            {/* Floating Neuron Inspector */}
            {inspectedNeuron && descriptor.visualizerKind === 'feedforward' && (
              <div className="absolute top-3 right-3 px-3 py-2 rounded-lg bg-slate-900/90 text-slate-100 border border-slate-700 text-[11px] font-mono shadow-lg space-y-0.5 max-w-[190px]">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-bold text-amber-400">{inspectedNeuron.label}</span>
                  <button
                    type="button"
                    onClick={() => setInspectedNeuron(null)}
                    className="text-slate-400 hover:text-white"
                  >
                    ✕
                  </button>
                </div>
                <div>z = {inspectedNeuron.z?.toFixed(4) ?? '—'}</div>
                <div>a = {inspectedNeuron.a?.toFixed(4) ?? '—'}</div>
                <div>b = {inspectedNeuron.bias?.toFixed(4) ?? '—'}</div>
                <div className="text-orange-300">δ = {inspectedNeuron.grad?.toFixed(4) ?? '—'}</div>
              </div>
            )}
          </div>

          <StepExplainer
            step={activeStep}
            stepIndex={activeStepIndex}
            totalSteps={sampleTrace?.steps.length ?? 0}
            sampleLabel={sampleTrace?.inputLabel}
          />

          {/* Compact Weight Matrix Heatmap row */}
          {snapshots.length > 0 && (
            <div className="p-3.5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400 mb-2">
                Live Weight Matrices (Blue = +, Orange = −)
              </div>
              <div className="flex flex-wrap gap-4">
                {snapshots.slice(0, 5).map((snap) => (
                  <WeightHeatmap
                    key={snap.layerId}
                    title={snap.layerId}
                    matrix={snap.weights}
                    isDark={isDark}
                  />
                ))}
              </div>
            </div>
          )}
        </section>

        {/* RIGHT PANE: Live Charts + Running Narration Log */}
        <aside className="space-y-3">
          {moduleId === 'ann' && ann2DData && (
            <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                  Decision Boundary
                </span>
                <span className="text-[10.5px] font-mono text-slate-400">{ann2DData.name}</span>
              </div>
              <DecisionBoundary
                samples={ann2DData.samples}
                predict={predict2D}
                version={boundaryVersion}
                highlightPoint={Array.isArray(sampleTrace?.input) && typeof sampleTrace.input[0] === 'number' ? (sampleTrace.input as number[]) : null}
                isDark={isDark}
              />
            </div>
          )}

          {moduleId === 'rnn' && seqData?.id === 'sine' && seqData.waveform && (
            <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark">
              <LossChart
                title="Sine Wave Prediction"
                isDark={isDark}
                height={130}
                yMin={-1.15}
                yMax={1.15}
                series={[
                  {
                    label: 'True sin(t)',
                    data: seqData.waveform.slice(seqData.seqLen),
                    color: '#38bdf8',
                  },
                  {
                    label: 'RNN ŷ',
                    data: lastWavePreds,
                    color: '#fb923c',
                    dashed: true,
                  },
                ]}
              />
            </div>
          )}

          {moduleId === 'lstm' && lastCharProbs.length > 0 && (
            <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark space-y-2">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                Top Next-Char Predictions
              </div>
              <div className="space-y-1.5">
                {lastCharProbs.map((item, idx) => (
                  <div key={idx} className="flex items-center gap-2 text-xs font-mono">
                    <span className="w-6 h-6 rounded bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 inline-flex items-center justify-center font-bold">
                      {item.ch}
                    </span>
                    <div className="flex-1 h-2.5 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                      <div
                        className="h-full bg-emerald-500 transition-all"
                        style={{ width: `${Math.round(item.prob * 100)}%` }}
                      />
                    </div>
                    <span className="w-11 text-right text-slate-500">
                      {(item.prob * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark space-y-4">
            <div className="space-y-2">
              <LossChart
                title={moduleId === 'lstm' && rnnReferenceLoss.length > 1 ? 'Loss (LSTM vs RNN)' : 'Training Loss'}
                series={lossSeries}
                isDark={isDark}
                height={136}
              />
              {moduleId === 'lstm' && (
                <button
                  type="button"
                  onClick={handleRunRnnBaseline}
                  className="w-full px-2.5 py-1.5 rounded-lg text-[11px] font-semibold bg-orange-50 hover:bg-orange-100 dark:bg-orange-950/40 dark:hover:bg-orange-900/50 text-orange-700 dark:text-orange-300 border border-orange-200 dark:border-orange-800/70 transition-colors"
                >
                  {rnnReferenceLoss.length > 1
                    ? '↻ Recompute Vanilla RNN Baseline'
                    : 'Compare vs Vanilla RNN on This Rhyme'}
                </button>
              )}
            </div>
            <LossChart
              title="Accuracy"
              series={[
                {
                  label: 'Accuracy',
                  data: accuracyHistory.map((a) => a * 100),
                  color: '#10b981',
                  fill: true,
                },
              ]}
              yMin={0}
              yMax={100}
              isDark={isDark}
              height={118}
            />
          </div>

          <div className="p-3.5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400 mb-2">
              Live Narration Log
            </div>
            <ul className="space-y-1 max-h-44 overflow-y-auto pr-1 text-[11px] font-mono">
              {logs.map((entry) => (
                <li
                  key={entry.id}
                  className={`px-2 py-1 rounded ${
                    entry.phase === 'forward'
                      ? 'text-sky-700 dark:text-sky-300 bg-sky-50/70 dark:bg-sky-950/40'
                      : entry.phase === 'backward'
                        ? 'text-orange-700 dark:text-orange-300 bg-orange-50/70 dark:bg-orange-950/40'
                        : 'text-slate-600 dark:text-slate-300 bg-slate-50 dark:bg-slate-800/50'
                  }`}
                >
                  {entry.message}
                </li>
              ))}
            </ul>
          </div>
        </aside>
      </div>
    </div>
  );
};
