import { computeLoss, computeOutputPreActivationGrad } from '../core/activations';
import { copyToNumberArray } from '../core/matrix';
import { createRng } from '../core/random';
import type {
  ActivationName,
  EpochSummary,
  LayerSnapshot,
  LossName,
  NetworkEngine,
  SampleTrace,
  StepTrace,
} from '../types';
import { DenseLayer } from './denseLayer';

export interface MLPConfig {
  layerSizes: number[];
  hiddenActivation?: ActivationName;
  layerActivations?: ActivationName[];
  outputActivation?: ActivationName;
  loss?: LossName;
  optimizer?: 'sgd' | 'adam';
  seed?: number;
}

export interface MLPSample {
  input: number[];
  target: number[];
  label?: string;
}

export class MLPNetwork implements NetworkEngine {
  readonly architecture = 'ann' as const;
  readonly config: Required<Omit<MLPConfig, 'layerActivations'>> & {
    layerActivations?: ActivationName[];
  };
  layers: DenseLayer[] = [];
  epoch = 0;

  private rng = createRng(42);
  private seed: number;

  constructor(config: MLPConfig) {
    if (config.layerSizes.length < 2) {
      throw new Error('MLP requires at least an input and output layer size.');
    }
    const outputSize = config.layerSizes[config.layerSizes.length - 1];
    const defaultOutputAct: ActivationName =
      config.outputActivation ?? (outputSize > 1 ? 'softmax' : 'sigmoid');
    const defaultLoss: LossName =
      config.loss ?? (defaultOutputAct === 'softmax' ? 'cross_entropy' : 'bce');

    this.seed = config.seed ?? 42;
    this.config = {
      layerSizes: config.layerSizes.slice(),
      hiddenActivation: config.hiddenActivation ?? 'tanh',
      layerActivations: config.layerActivations?.slice(),
      outputActivation: defaultOutputAct,
      loss: defaultLoss,
      optimizer: config.optimizer ?? 'adam',
      seed: this.seed,
    };

    this.buildLayers(this.seed);
  }

  private buildLayers(seed: number): void {
    this.rng = createRng(seed);
    this.layers = [];
    const sizes = this.config.layerSizes;
    for (let i = 0; i < sizes.length - 1; i++) {
      const isOutput = i === sizes.length - 2;
      const act =
        this.config.layerActivations?.[i] ??
        (isOutput ? this.config.outputActivation : this.config.hiddenActivation);
      const id = isOutput ? `output-${i + 1}` : `hidden-${i + 1}`;
      this.layers.push(new DenseLayer(id, sizes[i], sizes[i + 1], act, this.rng, isOutput));
    }
    this.epoch = 0;
  }

  reset(seed?: number): void {
    this.seed = seed ?? this.seed;
    this.buildLayers(this.seed);
  }

  getParameterCount(): number {
    return this.layers.reduce((acc, layer) => acc + layer.getParameterCount(), 0);
  }

  getSnapshots(): LayerSnapshot[] {
    return this.layers.map((l) => l.toSnapshot());
  }

  predict(input: ArrayLike<number>): Float32Array {
    let current: ArrayLike<number> = input;
    for (let i = 0; i < this.layers.length; i++) {
      current = this.layers[i].forward(current);
    }
    return current as Float32Array;
  }

  forward(input: ArrayLike<number>): Float32Array {
    return this.predict(input);
  }

  /**
   * Async generator yielding one StepTrace per layer left-to-right so the UI can animate each step.
   */
  async *forwardSteps(input: number[]): AsyncGenerator<StepTrace> {
    yield {
      layerId: 'input-0',
      layerType: 'input',
      phase: 'forward',
      stepIndex: 0,
      label: 'Input Layer',
      inputs: copyToNumberArray(input, 16),
      weights: [],
      preActivations: copyToNumberArray(input, 16),
      activations: copyToNumberArray(input, 16),
      narration: `Feeding sample vector x = [${input
        .slice(0, 4)
        .map((v) => v.toFixed(2))
        .join(', ')}${input.length > 4 ? ', …' : ''}] into the input layer.`,
      formula: `a^{(0)} = x \\in \\mathbb{R}^{${input.length}}`,
      meta: { inSize: input.length, outSize: input.length },
    };

    let current: ArrayLike<number> = input;
    for (let i = 0; i < this.layers.length; i++) {
      current = this.layers[i].forward(current);
      yield this.layers[i].createForwardTrace(i + 1);
    }
  }

  /**
   * Backward pass for a single sample (assuming forward(input) was just called).
   * Returns total loss.
   */
  backward(target: ArrayLike<number>, accumulate = true): number {
    const outLayer = this.layers[this.layers.length - 1];
    const pred = outLayer.lastA;
    const loss = computeLoss(this.config.loss, pred, target);

    const outDZ = computeOutputPreActivationGrad(
      this.config.loss,
      outLayer.activation,
      pred,
      outLayer.lastZ,
      target,
    );
    let dPrev = outLayer.backwardFromDZ(outDZ, accumulate);

    for (let i = this.layers.length - 2; i >= 0; i--) {
      dPrev = this.layers[i].backward(dPrev, accumulate);
    }
    return loss;
  }

  /**
   * Async generator yielding one StepTrace per layer right-to-left during backpropagation.
   */
  async *backwardSteps(target: number[], accumulate = false): AsyncGenerator<StepTrace> {
    const outLayer = this.layers[this.layers.length - 1];
    const loss = computeLoss(this.config.loss, outLayer.lastA, target);
    const outDZ = computeOutputPreActivationGrad(
      this.config.loss,
      outLayer.activation,
      outLayer.lastA,
      outLayer.lastZ,
      target,
    );

    let dPrev = outLayer.backwardFromDZ(outDZ, accumulate);
    yield outLayer.createBackwardTrace(this.layers.length, loss);

    for (let i = this.layers.length - 2; i >= 0; i--) {
      dPrev = this.layers[i].backward(dPrev, accumulate);
      yield this.layers[i].createBackwardTrace(i + 1);
    }
  }

  zeroGrad(): void {
    for (const layer of this.layers) {
      layer.zeroGrad();
    }
  }

  applyUpdate(learningRate: number, batchSize: number): void {
    for (const layer of this.layers) {
      layer.applyUpdate(learningRate, batchSize, this.config.optimizer);
    }
  }

  private isCorrect(pred: ArrayLike<number>, target: ArrayLike<number>): boolean {
    if (pred.length === 1) {
      const thresh = this.config.outputActivation === 'tanh' ? 0 : 0.5;
      const pClass = pred[0] >= thresh ? 1 : 0;
      const tClass = target[0] >= thresh ? 1 : 0;
      return pClass === tClass;
    }
    let pArg = 0;
    let tArg = 0;
    for (let i = 1; i < pred.length; i++) {
      if (pred[i] > pred[pArg]) pArg = i;
      if (target[i] > target[tArg]) tArg = i;
    }
    return pArg === tArg;
  }

  /**
   * Synchronously computes and records one full forward + backward + update trace
   * WITHOUT permanently mutating weights (so the visualizer can replay it safely).
   */
  traceSample(input: number[], target: number[], learningRate: number): SampleTrace {
    const forwardSteps: StepTrace[] = [];
    forwardSteps.push({
      layerId: 'input-0',
      layerType: 'input',
      phase: 'forward',
      stepIndex: 0,
      label: 'Input Layer',
      inputs: copyToNumberArray(input, 16),
      weights: [],
      preActivations: copyToNumberArray(input, 16),
      activations: copyToNumberArray(input, 16),
      narration: `Feeding sample x = [${input
        .slice(0, 4)
        .map((v) => v.toFixed(2))
        .join(', ')}${input.length > 4 ? ', …' : ''}] into the network.`,
      formula: `a^{(0)} = x \\in \\mathbb{R}^{${input.length}}`,
      meta: { inSize: input.length, outSize: input.length },
    });

    let current: ArrayLike<number> = input;
    for (let i = 0; i < this.layers.length; i++) {
      current = this.layers[i].forward(current);
      forwardSteps.push(this.layers[i].createForwardTrace(i + 1));
    }

    const prediction = copyToNumberArray(current);
    const loss = computeLoss(this.config.loss, prediction, target);
    const correct = this.isCorrect(prediction, target);

    const outLayer = this.layers[this.layers.length - 1];
    const outDZ = computeOutputPreActivationGrad(
      this.config.loss,
      outLayer.activation,
      outLayer.lastA,
      outLayer.lastZ,
      target,
    );

    const backwardSteps: StepTrace[] = [];
    let dPrev = outLayer.backwardFromDZ(outDZ, false);
    backwardSteps.push(outLayer.createBackwardTrace(this.layers.length, loss));

    for (let i = this.layers.length - 2; i >= 0; i--) {
      dPrev = this.layers[i].backward(dPrev, false);
      backwardSteps.push(this.layers[i].createBackwardTrace(i + 1));
    }

    const updateSteps: StepTrace[] = [];
    for (let i = 0; i < this.layers.length; i++) {
      updateSteps.push(this.layers[i].createUpdateTrace(i + 1, learningRate));
    }

    return {
      input: input.slice(),
      target: target.slice(),
      prediction,
      loss,
      correct,
      forwardSteps,
      backwardSteps,
      updateSteps,
      steps: [...forwardSteps, ...backwardSteps, ...updateSteps],
    };
  }

  trainEpoch(dataset: MLPSample[], batchSize: number, learningRate: number): EpochSummary {
    const order = this.rng.shuffle(dataset);
    const effectiveBatch = Math.max(1, Math.min(batchSize, order.length));
    let totalLoss = 0;
    let correctCount = 0;

    // Pick one representative sample for slow-motion replay before weights finish changing
    const sampleIdx = Math.min(order.length - 1, this.epoch % Math.max(1, order.length));
    const repSample = order[sampleIdx];
    const sampleTrace = this.traceSample(repSample.input, repSample.target, learningRate);
    sampleTrace.inputLabel = repSample.label;

    let batchCount = 0;
    this.zeroGrad();
    for (let i = 0; i < order.length; i++) {
      const sample = order[i];
      const pred = this.forward(sample.input);
      if (this.isCorrect(pred, sample.target)) {
        correctCount += 1;
      }
      totalLoss += this.backward(sample.target, true);
      batchCount += 1;

      if (batchCount >= effectiveBatch || i === order.length - 1) {
        this.applyUpdate(learningRate, batchCount);
        batchCount = 0;
      }
    }

    this.epoch += 1;
    const avgLoss = totalLoss / Math.max(1, order.length);
    const accuracy = correctCount / Math.max(1, order.length);

    return {
      epoch: this.epoch,
      avgLoss,
      accuracy,
      sampleTrace,
    };
  }
}
