export type ActivationName = 'sigmoid' | 'tanh' | 'relu' | 'softmax' | 'linear';

export type LossName = 'mse' | 'bce' | 'cross_entropy';

export type TimeScaleMode = 'neuron' | 'pass' | 'epoch';

/**
 * Shared trace contract implemented by every layer/cell type (MLP, RNN, LSTM).
 * The visualizer inspects StepTrace objects without special-casing layer math.
 */
export interface StepTrace {
  layerId: string;
  layerType?: 'input' | 'dense' | 'rnn' | 'lstm' | 'output';
  phase?: 'forward' | 'backward' | 'update';
  stepIndex?: number;
  label?: string;
  inputs: number[];
  weights: number[][];
  biases?: number[];
  preActivations: number[];
  activations: number[];
  gradients?: number[];
  inputGradients?: number[];
  weightGradients?: number[][];
  biasGradients?: number[];
  gateValues?: Record<string, number[]>;
  gateGradients?: Record<string, number[]>;
  gradNorm?: number;
  cellGradNorm?: number;
  loss?: number;
  prediction?: number[];
  target?: number[];
  activation?: ActivationName;
  narration?: string;
  formula?: string;
  meta?: Record<string, number | string>;
}

export interface SampleTrace {
  sampleIndex?: number;
  inputLabel?: string;
  targetLabel?: string;
  input: number[] | number[][];
  target: number[] | number[][];
  prediction: number[];
  loss: number;
  correct?: boolean;
  forwardSteps: StepTrace[];
  backwardSteps: StepTrace[];
  updateSteps: StepTrace[];
  /** Ordered flat timeline: forward -> backward -> update */
  steps: StepTrace[];
}

export interface EpochSummary {
  epoch: number;
  avgLoss: number;
  accuracy: number;
  sampleTrace: SampleTrace;
  /** Optional per-timestep gradient norms from the epoch's representative sample (RNN/LSTM) */
  timestepGradNorms?: number[];
  cellGradNorms?: number[];
}

export interface LayerSnapshot {
  layerId: string;
  type: 'dense' | 'rnn' | 'lstm';
  rows: number;
  cols: number;
  weights: number[][];
  biases: number[];
  lastActivation?: number[];
  lastGradNorm?: number;
}

export interface NetworkEngine {
  readonly architecture: 'ann' | 'rnn' | 'lstm';
  readonly epoch: number;
  reset(seed?: number): void;
  getSnapshots(): LayerSnapshot[];
  getParameterCount(): number;
  trainEpoch(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    dataset: any[],
    batchSize: number,
    learningRate: number,
  ): EpochSummary;
  traceSample(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    input: any,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    target: any,
    learningRate: number,
  ): SampleTrace;
}
