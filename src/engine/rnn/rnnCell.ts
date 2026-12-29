import {
  activationSymbol,
  applyActivation,
  applyActivationDeriv,
  computeLoss,
  computeOutputPreActivationGrad,
} from '../core/activations';
import {
  clipInPlace,
  copyToNumberArray,
  createMatrix,
  matTransposeVecAccum,
  matVecMulAdd,
  outerAccum,
  to2DArray,
  vecNorm,
  xavierInit,
  zeros,
  type Matrix,
} from '../core/matrix';
import { createRng, type Rng } from '../core/random';
import type {
  ActivationName,
  EpochSummary,
  LayerSnapshot,
  LossName,
  NetworkEngine,
  SampleTrace,
  StepTrace,
} from '../types';

export interface RNNConfig {
  inputSize: number;
  hiddenSize: number;
  outputSize: number;
  activation?: ActivationName;
  outputActivation?: ActivationName;
  loss?: LossName;
  taskMode?: 'many_to_one' | 'many_to_many';
  optimizer?: 'sgd' | 'adam';
  clipGradNorm?: number;
  /** Optional scale for W_hh initialization (useful to show vanishing vs stable gradients). */
  recurrentInitScale?: number;
  seed?: number;
}

export interface SequenceSample {
  input: number[][]; // [T][inputSize]
  target: number[][]; // [1][outputSize] for many_to_one or [T][outputSize] for many_to_many
  label?: string;
}

interface RNNStepCache {
  t: number;
  x: Float32Array;
  hPrev: Float32Array;
  zH: Float32Array;
  h: Float32Array;
  zY: Float32Array;
  y: Float32Array;
  dY: Float32Array;
  dH: Float32Array;
  dZ: Float32Array;
  dX: Float32Array;
}

const TRACE_MAX = 12;

/**
 * Hand-derived Vanilla RNN Cell unrolled over time.
 * Exposes every hidden state h_t and exact BPTT gradient norm ||dL/dh_t|| per timestep
 * so students can directly watch vanishing gradients shrink backwards through time.
 */
export class RNNCell implements NetworkEngine {
  readonly architecture = 'rnn' as const;
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly outputSize: number;
  readonly activation: ActivationName;
  readonly outputActivation: ActivationName;
  readonly lossName: LossName;
  readonly taskMode: 'many_to_one' | 'many_to_many';
  readonly optimizer: 'sgd' | 'adam';
  readonly clipGradNorm: number;
  readonly recurrentInitScale: number;

  Wxh: Matrix; // (hidden, input)
  Whh: Matrix; // (hidden, hidden)
  bh: Float32Array; // (hidden)
  Why: Matrix; // (output, hidden)
  by: Float32Array; // (output)

  gradWxh: Matrix;
  gradWhh: Matrix;
  gradBh: Float32Array;
  gradWhy: Matrix;
  gradBy: Float32Array;

  // Adam moments
  private mWxh: Matrix;
  private vWxh: Matrix;
  private mWhh: Matrix;
  private vWhh: Matrix;
  private mBh: Float32Array;
  private vBh: Float32Array;
  private mWhy: Matrix;
  private vWhy: Matrix;
  private mBy: Float32Array;
  private vBy: Float32Array;
  private adamStep = 0;

  cache: RNNStepCache[] = [];
  epoch = 0;

  private rng: Rng;
  private seed: number;

  constructor(config: RNNConfig) {
    this.inputSize = config.inputSize;
    this.hiddenSize = config.hiddenSize;
    this.outputSize = config.outputSize;
    this.activation = config.activation ?? 'tanh';
    this.outputActivation = config.outputActivation ?? 'linear';
    this.lossName = config.loss ?? (this.outputActivation === 'softmax' ? 'cross_entropy' : 'mse');
    this.taskMode = config.taskMode ?? 'many_to_one';
    this.optimizer = config.optimizer ?? 'adam';
    this.clipGradNorm = config.clipGradNorm ?? 5.0;
    this.recurrentInitScale = config.recurrentInitScale ?? 0.65;
    this.seed = config.seed ?? 101;
    this.rng = createRng(this.seed);

    this.Wxh = createMatrix(this.hiddenSize, this.inputSize);
    this.Whh = createMatrix(this.hiddenSize, this.hiddenSize);
    this.bh = zeros(this.hiddenSize);
    this.Why = createMatrix(this.outputSize, this.hiddenSize);
    this.by = zeros(this.outputSize);

    this.gradWxh = createMatrix(this.hiddenSize, this.inputSize);
    this.gradWhh = createMatrix(this.hiddenSize, this.hiddenSize);
    this.gradBh = zeros(this.hiddenSize);
    this.gradWhy = createMatrix(this.outputSize, this.hiddenSize);
    this.gradBy = zeros(this.outputSize);

    this.mWxh = createMatrix(this.hiddenSize, this.inputSize);
    this.vWxh = createMatrix(this.hiddenSize, this.inputSize);
    this.mWhh = createMatrix(this.hiddenSize, this.hiddenSize);
    this.vWhh = createMatrix(this.hiddenSize, this.hiddenSize);
    this.mBh = zeros(this.hiddenSize);
    this.vBh = zeros(this.hiddenSize);
    this.mWhy = createMatrix(this.outputSize, this.hiddenSize);
    this.vWhy = createMatrix(this.outputSize, this.hiddenSize);
    this.mBy = zeros(this.outputSize);
    this.vBy = zeros(this.outputSize);

    this.initWeights(this.seed);
  }

  private initWeights(seed: number): void {
    this.rng = createRng(seed);
    this.Wxh = xavierInit(this.hiddenSize, this.inputSize, this.rng, 1.0);
    // Modest recurrent scale highlights vanishing gradients cleanly on vanilla RNN
    this.Whh = xavierInit(this.hiddenSize, this.hiddenSize, this.rng, this.recurrentInitScale);
    this.bh.fill(0);
    this.Why = xavierInit(this.outputSize, this.hiddenSize, this.rng, 1.0);
    this.by.fill(0);

    this.mWxh.data.fill(0);
    this.vWxh.data.fill(0);
    this.mWhh.data.fill(0);
    this.vWhh.data.fill(0);
    this.mBh.fill(0);
    this.vBh.fill(0);
    this.mWhy.data.fill(0);
    this.vWhy.data.fill(0);
    this.mBy.fill(0);
    this.vBy.fill(0);
    this.adamStep = 0;
    this.epoch = 0;
    this.cache = [];
    this.zeroGrad();
  }

  reset(seed?: number): void {
    this.seed = seed ?? this.seed;
    this.initWeights(this.seed);
  }

  getParameterCount(): number {
    return (
      this.Wxh.data.length +
      this.Whh.data.length +
      this.bh.length +
      this.Why.data.length +
      this.by.length
    );
  }

  getSnapshots(): LayerSnapshot[] {
    const lastStep = this.cache[this.cache.length - 1];
    return [
      {
        layerId: 'rnn-wxh',
        type: 'rnn',
        rows: this.hiddenSize,
        cols: this.inputSize,
        weights: to2DArray(this.Wxh, TRACE_MAX, TRACE_MAX),
        biases: copyToNumberArray(this.bh, TRACE_MAX),
        lastActivation: lastStep ? copyToNumberArray(lastStep.h, TRACE_MAX) : [],
        lastGradNorm: lastStep ? vecNorm(lastStep.dH) : 0,
      },
      {
        layerId: 'rnn-whh',
        type: 'rnn',
        rows: this.hiddenSize,
        cols: this.hiddenSize,
        weights: to2DArray(this.Whh, TRACE_MAX, TRACE_MAX),
        biases: copyToNumberArray(this.bh, TRACE_MAX),
        lastActivation: lastStep ? copyToNumberArray(lastStep.h, TRACE_MAX) : [],
        lastGradNorm: lastStep ? vecNorm(lastStep.dH) : 0,
      },
    ];
  }

  zeroGrad(): void {
    this.gradWxh.data.fill(0);
    this.gradWhh.data.fill(0);
    this.gradBh.fill(0);
    this.gradWhy.data.fill(0);
    this.gradBy.fill(0);
  }

  forward(sequence: number[][]): number[][] {
    const T = sequence.length;
    this.cache = [];
    let hPrev = zeros(this.hiddenSize);
    const outputs: number[][] = [];

    for (let t = 0; t < T; t++) {
      const x = new Float32Array(this.inputSize);
      for (let i = 0; i < this.inputSize; i++) x[i] = sequence[t][i];

      const zH = zeros(this.hiddenSize);
      matVecMulAdd(this.Wxh, x, this.bh, zH);
      const hhContrib = zeros(this.hiddenSize);
      matVecMulAdd(this.Whh, hPrev, null, hhContrib);
      for (let j = 0; j < this.hiddenSize; j++) {
        zH[j] += hhContrib[j];
      }

      const h = applyActivation(this.activation, zH);
      const zY = zeros(this.outputSize);
      matVecMulAdd(this.Why, h, this.by, zY);
      const y = applyActivation(this.outputActivation, zY);

      this.cache.push({
        t,
        x,
        hPrev,
        zH,
        h,
        zY,
        y,
        dY: zeros(this.outputSize),
        dH: zeros(this.hiddenSize),
        dZ: zeros(this.hiddenSize),
        dX: zeros(this.inputSize),
      });

      outputs.push(copyToNumberArray(y));
      hPrev = h;
    }

    return outputs;
  }

  backward(targets: number[][], accumulate = true): number {
    const T = this.cache.length;
    if (T === 0) return 0;

    let totalLoss = 0;
    let dhNext = zeros(this.hiddenSize);
    const denom = this.taskMode === 'many_to_many' ? Math.max(1, T) : 1;

    for (let t = T - 1; t >= 0; t--) {
      const step = this.cache[t];
      step.dY.fill(0);

      const isSupervised =
        this.taskMode === 'many_to_many' || (this.taskMode === 'many_to_one' && t === T - 1);

      if (isSupervised) {
        const target =
          this.taskMode === 'many_to_one' ? targets[targets.length - 1] : targets[t];
        totalLoss += computeLoss(this.lossName, step.y, target) / denom;
        const dY = computeOutputPreActivationGrad(
          this.lossName,
          this.outputActivation,
          step.y,
          step.zY,
          target,
        );
        for (let k = 0; k < this.outputSize; k++) {
          step.dY[k] = dY[k] / denom;
        }
        if (accumulate) {
          outerAccum(this.gradWhy, step.dY, step.h, 1);
          for (let k = 0; k < this.outputSize; k++) {
            this.gradBy[k] += step.dY[k];
          }
        }
      }

      // dL/dh_t = W_hy^T * dL/dy_t + dh_next
      step.dH.set(dhNext);
      if (isSupervised) {
        matTransposeVecAccum(this.Why, step.dY, step.dH);
      }

      // dL/dz_t = dL/dh_t * act'(z_t, h_t)
      for (let j = 0; j < this.hiddenSize; j++) {
        step.dZ[j] = step.dH[j] * applyActivationDeriv(this.activation, step.zH, step.h, j);
      }

      if (accumulate) {
        outerAccum(this.gradWxh, step.dZ, step.x, 1);
        outerAccum(this.gradWhh, step.dZ, step.hPrev, 1);
        for (let j = 0; j < this.hiddenSize; j++) {
          this.gradBh[j] += step.dZ[j];
        }
      }

      step.dX.fill(0);
      matTransposeVecAccum(this.Wxh, step.dZ, step.dX);

      // Propagate gradient backwards through W_hh (this repeated multiplication causes vanishing!)
      const newDhNext = zeros(this.hiddenSize);
      matTransposeVecAccum(this.Whh, step.dZ, newDhNext);
      dhNext = newDhNext;
    }

    return totalLoss;
  }

  private applyAdamParam(
    param: Float32Array,
    grad: Float32Array,
    m: Float32Array,
    v: Float32Array,
    lr: number,
    invBatch: number,
    b1Corr: number,
    b2Corr: number,
  ): void {
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    for (let i = 0; i < param.length; i++) {
      const g = grad[i] * invBatch;
      m[i] = beta1 * m[i] + (1 - beta1) * g;
      v[i] = beta2 * v[i] + (1 - beta2) * g * g;
      param[i] -= (lr * (m[i] / b1Corr)) / (Math.sqrt(v[i] / b2Corr) + eps);
    }
  }

  applyUpdate(learningRate: number, batchSize: number): void {
    const invBatch = 1 / Math.max(1, batchSize);
    if (this.clipGradNorm > 0) {
      clipInPlace(this.gradWxh.data, this.clipGradNorm * batchSize);
      clipInPlace(this.gradWhh.data, this.clipGradNorm * batchSize);
      clipInPlace(this.gradWhy.data, this.clipGradNorm * batchSize);
    }
    if (this.optimizer === 'adam') {
      this.adamStep += 1;
      const b1Corr = 1 - Math.pow(0.9, this.adamStep);
      const b2Corr = 1 - Math.pow(0.999, this.adamStep);
      this.applyAdamParam(
        this.Wxh.data,
        this.gradWxh.data,
        this.mWxh.data,
        this.vWxh.data,
        learningRate,
        invBatch,
        b1Corr,
        b2Corr,
      );
      this.applyAdamParam(
        this.Whh.data,
        this.gradWhh.data,
        this.mWhh.data,
        this.vWhh.data,
        learningRate,
        invBatch,
        b1Corr,
        b2Corr,
      );
      this.applyAdamParam(
        this.bh,
        this.gradBh,
        this.mBh,
        this.vBh,
        learningRate,
        invBatch,
        b1Corr,
        b2Corr,
      );
      this.applyAdamParam(
        this.Why.data,
        this.gradWhy.data,
        this.mWhy.data,
        this.vWhy.data,
        learningRate,
        invBatch,
        b1Corr,
        b2Corr,
      );
      this.applyAdamParam(
        this.by,
        this.gradBy,
        this.mBy,
        this.vBy,
        learningRate,
        invBatch,
        b1Corr,
        b2Corr,
      );
    } else {
      for (let i = 0; i < this.Wxh.data.length; i++)
        this.Wxh.data[i] -= learningRate * this.gradWxh.data[i] * invBatch;
      for (let i = 0; i < this.Whh.data.length; i++)
        this.Whh.data[i] -= learningRate * this.gradWhh.data[i] * invBatch;
      for (let i = 0; i < this.bh.length; i++)
        this.bh[i] -= learningRate * this.gradBh[i] * invBatch;
      for (let i = 0; i < this.Why.data.length; i++)
        this.Why.data[i] -= learningRate * this.gradWhy.data[i] * invBatch;
      for (let i = 0; i < this.by.length; i++)
        this.by[i] -= learningRate * this.gradBy[i] * invBatch;
    }
    this.zeroGrad();
  }

  async *forwardSteps(sequence: number[][]): AsyncGenerator<StepTrace> {
    this.forward(sequence);
    const sym = activationSymbol(this.activation);
    for (let t = 0; t < this.cache.length; t++) {
      const s = this.cache[t];
      yield {
        layerId: `rnn-t${t}`,
        layerType: 'rnn',
        phase: 'forward',
        stepIndex: t,
        label: `Timestep t = ${t}`,
        inputs: copyToNumberArray(s.x, TRACE_MAX),
        weights: to2DArray(this.Whh, TRACE_MAX, TRACE_MAX),
        biases: copyToNumberArray(this.bh, TRACE_MAX),
        preActivations: copyToNumberArray(s.zH, TRACE_MAX),
        activations: copyToNumberArray(s.h, TRACE_MAX),
        prediction: copyToNumberArray(s.y, TRACE_MAX),
        activation: this.activation,
        gateValues: {
          hidden: copyToNumberArray(s.h, TRACE_MAX),
          prevHidden: copyToNumberArray(s.hPrev, TRACE_MAX),
        },
        narration: `t=${t}: combined input x_${t} (${s.x[0].toFixed(2)}) with previous memory h_${t - 1} to produce h_${t} and ŷ_${t}=${s.y[0].toFixed(2)}.`,
        formula: `h_{${t}} = ${sym}(W_{xh} x_{${t}} + W_{hh} h_{${t - 1}} + b_h), \\quad \\hat{y}_{${t}} = W_{hy} h_{${t}} + b_y`,
        meta: { t, seqLen: this.cache.length },
      };
    }
  }

  async *backwardSteps(targets: number[][], accumulate = false): AsyncGenerator<StepTrace> {
    const loss = this.backward(targets, accumulate);
    for (let t = this.cache.length - 1; t >= 0; t--) {
      const s = this.cache[t];
      const norm = vecNorm(s.dH);
      yield {
        layerId: `rnn-t${t}`,
        layerType: 'rnn',
        phase: 'backward',
        stepIndex: t,
        label: `BPTT t = ${t}`,
        inputs: copyToNumberArray(s.x, TRACE_MAX),
        weights: to2DArray(this.Whh, TRACE_MAX, TRACE_MAX),
        preActivations: copyToNumberArray(s.zH, TRACE_MAX),
        activations: copyToNumberArray(s.h, TRACE_MAX),
        gradients: copyToNumberArray(s.dH, TRACE_MAX),
        inputGradients: copyToNumberArray(s.dX, TRACE_MAX),
        gradNorm: norm,
        loss,
        activation: this.activation,
        narration: `BPTT at t=${t}: gradient norm ||∂L/∂h_${t}|| = ${norm.toExponential(2)}. Notice how multiplying by W_hh shrinks earlier steps!`,
        formula: `\\frac{\\partial \\mathcal{L}}{\\partial h_{${t}}} = W_{hh}^\\top \\delta_{${t + 1}} \\implies \\|\\nabla h_{${t}}\\|_2 = ${norm.toFixed(4)}`,
        meta: { t, seqLen: this.cache.length },
      };
    }
  }

  traceSample(sequence: number[][], targets: number[][], learningRate: number): SampleTrace {
    const sym = activationSymbol(this.activation);
    const outputs = this.forward(sequence);
    const loss = this.backward(targets, false);
    const finalPred = outputs[outputs.length - 1] ?? [];
    const finalTarget = targets[targets.length - 1] ?? [];

    const forwardSteps: StepTrace[] = this.cache.map((s, t) => ({
      layerId: `rnn-t${t}`,
      layerType: 'rnn',
      phase: 'forward',
      stepIndex: t,
      label: `t = ${t}`,
      inputs: copyToNumberArray(s.x, TRACE_MAX),
      weights: to2DArray(this.Whh, TRACE_MAX, TRACE_MAX),
      biases: copyToNumberArray(this.bh, TRACE_MAX),
      preActivations: copyToNumberArray(s.zH, TRACE_MAX),
      activations: copyToNumberArray(s.h, TRACE_MAX),
      prediction: copyToNumberArray(s.y, TRACE_MAX),
      activation: this.activation,
      gateValues: {
        hidden: copyToNumberArray(s.h, TRACE_MAX),
        prevHidden: copyToNumberArray(s.hPrev, TRACE_MAX),
      },
      narration: `Step t=${t}: blended input x_${t} (${s.x[0].toFixed(2)}) with previous hidden state h_${t - 1} to compute h_${t}.`,
      formula: `h_{${t}} = ${sym}(W_{xh} x_{${t}} + W_{hh} h_{${t - 1}} + b_h)`,
      meta: { t, seqLen: this.cache.length },
    }));

    const backwardSteps: StepTrace[] = [];
    for (let t = this.cache.length - 1; t >= 0; t--) {
      const s = this.cache[t];
      const norm = vecNorm(s.dH);
      backwardSteps.push({
        layerId: `rnn-t${t}`,
        layerType: 'rnn',
        phase: 'backward',
        stepIndex: t,
        label: `BPTT t = ${t}`,
        inputs: copyToNumberArray(s.x, TRACE_MAX),
        weights: to2DArray(this.Whh, TRACE_MAX, TRACE_MAX),
        preActivations: copyToNumberArray(s.zH, TRACE_MAX),
        activations: copyToNumberArray(s.h, TRACE_MAX),
        gradients: copyToNumberArray(s.dH, TRACE_MAX),
        inputGradients: copyToNumberArray(s.dX, TRACE_MAX),
        gradNorm: norm,
        loss,
        activation: this.activation,
        narration: `BPTT t=${t}: ||∂L/∂h_${t}|| = ${norm.toFixed(4)} — gradient flows backward through W_hh.`,
        formula: `\\frac{\\partial \\mathcal{L}}{\\partial h_{${t}}} = \\left(W_{hh}^\\top \\operatorname{diag}(${sym}'(z_{${t + 1}}))\\right) \\frac{\\partial \\mathcal{L}}{\\partial h_{${t + 1}}}`,
        meta: { t, seqLen: this.cache.length },
      });
    }

    const updateSteps: StepTrace[] = [
      {
        layerId: 'rnn-update',
        layerType: 'rnn',
        phase: 'update',
        stepIndex: this.cache.length,
        label: 'Shared Weight Update',
        inputs: [],
        weights: to2DArray(this.Whh, TRACE_MAX, TRACE_MAX),
        preActivations: [],
        activations: copyToNumberArray(this.cache[this.cache.length - 1]?.h ?? [], TRACE_MAX),
        gradNorm: vecNorm(this.cache[this.cache.length - 1]?.dH ?? []),
        narration: `Applied accumulated BPTT gradients across all timesteps to shared W_xh, W_hh, and W_hy (η = ${learningRate}).`,
        formula: `W_{hh} \\leftarrow W_{hh} - ${learningRate} \\sum_{t=0}^{T-1} \\frac{\\partial \\mathcal{L}}{\\partial W_{hh}}^{(t)}`,
        meta: { learningRate },
      },
    ];

    const correct =
      this.outputActivation === 'softmax'
        ? argmax(finalPred) === argmax(finalTarget)
        : Math.abs((finalPred[0] ?? 0) - (finalTarget[0] ?? 0)) < 0.15;

    return {
      input: sequence,
      target: targets,
      prediction: finalPred,
      loss,
      correct,
      forwardSteps,
      backwardSteps,
      updateSteps,
      steps: [...forwardSteps, ...backwardSteps, ...updateSteps],
    };
  }

  trainEpoch(dataset: SequenceSample[], batchSize: number, learningRate: number): EpochSummary {
    const order = this.rng.shuffle(dataset);
    const effectiveBatch = Math.max(1, Math.min(batchSize, order.length));
    let totalLoss = 0;
    let correctCount = 0;

    const repIdx = Math.min(order.length - 1, this.epoch % Math.max(1, order.length));
    const rep = order[repIdx];
    const sampleTrace = this.traceSample(rep.input, rep.target, learningRate);
    sampleTrace.inputLabel = rep.label;

    const timestepGradNorms = this.cache.map((s) => vecNorm(s.dH));

    let batchCount = 0;
    this.zeroGrad();
    for (let i = 0; i < order.length; i++) {
      const sample = order[i];
      const preds = this.forward(sample.input);
      totalLoss += this.backward(sample.target, true);

      if (this.taskMode === 'many_to_one') {
        const p = preds[preds.length - 1];
        const y = sample.target[sample.target.length - 1];
        if (this.outputActivation === 'softmax') {
          if (argmax(p) === argmax(y)) correctCount += 1;
        } else if (Math.abs((p[0] ?? 0) - (y[0] ?? 0)) < 0.15) {
          correctCount += 1;
        }
      } else {
        let stepHits = 0;
        for (let t = 0; t < preds.length; t++) {
          if (this.outputActivation === 'softmax') {
            if (argmax(preds[t]) === argmax(sample.target[t])) stepHits += 1;
          } else if (Math.abs((preds[t][0] ?? 0) - (sample.target[t][0] ?? 0)) < 0.15) {
            stepHits += 1;
          }
        }
        correctCount += stepHits / Math.max(1, preds.length);
      }

      batchCount += 1;
      if (batchCount >= effectiveBatch || i === order.length - 1) {
        this.applyUpdate(learningRate, batchCount);
        batchCount = 0;
      }
    }

    this.epoch += 1;
    return {
      epoch: this.epoch,
      avgLoss: totalLoss / Math.max(1, order.length),
      accuracy: correctCount / Math.max(1, order.length),
      sampleTrace,
      timestepGradNorms,
    };
  }
}

function argmax(arr: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] > arr[best]) best = i;
  }
  return best;
}
