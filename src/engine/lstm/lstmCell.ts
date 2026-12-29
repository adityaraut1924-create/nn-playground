import {
  applyActivation,
  computeLoss,
  computeOutputPreActivationGrad,
  sigmoid,
  tanhAct,
} from '../core/activations';
import {
  clipInPlace,
  concatVec,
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
import type { SequenceSample } from '../rnn/rnnCell';

export interface LSTMConfig {
  inputSize: number;
  hiddenSize: number;
  outputSize: number;
  outputActivation?: ActivationName;
  loss?: LossName;
  taskMode?: 'many_to_one' | 'many_to_many';
  optimizer?: 'sgd' | 'adam';
  clipGradNorm?: number;
  forgetBias?: number;
  seed?: number;
}

interface LSTMStepCache {
  t: number;
  x: Float32Array;
  hPrev: Float32Array;
  cPrev: Float32Array;
  concat: Float32Array;
  f: Float32Array; // forget gate
  i: Float32Array; // input gate
  g: Float32Array; // candidate cell update (c-tilde)
  o: Float32Array; // output gate
  c: Float32Array; // cell state
  tc: Float32Array; // tanh(c)
  h: Float32Array; // hidden state
  zY: Float32Array;
  y: Float32Array;
  dY: Float32Array;
  dH: Float32Array;
  dC: Float32Array;
  df: Float32Array;
  di: Float32Array;
  dg: Float32Array;
  do: Float32Array;
  dX: Float32Array;
}

const TRACE_MAX = 12;

/**
 * Hand-derived LSTM Cell with explicit forget, input, candidate, and output gates
 * plus an additive cell-state conveyor belt (c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t).
 */
export class LSTMCell implements NetworkEngine {
  readonly architecture = 'lstm' as const;
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly outputSize: number;
  readonly concatSize: number;
  readonly outputActivation: ActivationName;
  readonly lossName: LossName;
  readonly taskMode: 'many_to_one' | 'many_to_many';
  readonly optimizer: 'sgd' | 'adam';
  readonly clipGradNorm: number;
  readonly forgetBias: number;

  // Gate parameters: each W has shape (hiddenSize, hiddenSize + inputSize)
  Wf: Matrix;
  bf: Float32Array;
  Wi: Matrix;
  bi: Float32Array;
  Wg: Matrix;
  bg: Float32Array;
  Wo: Matrix;
  bo: Float32Array;
  Why: Matrix;
  by: Float32Array;

  // Accumulated gradients
  gradWf: Matrix;
  gradBf: Float32Array;
  gradWi: Matrix;
  gradBi: Float32Array;
  gradWg: Matrix;
  gradBg: Float32Array;
  gradWo: Matrix;
  gradBo: Float32Array;
  gradWhy: Matrix;
  gradBy: Float32Array;

  // Adam state
  private adamState: Record<string, { m: Float32Array; v: Float32Array }> = {};
  private adamStep = 0;

  cache: LSTMStepCache[] = [];
  epoch = 0;

  private rng: Rng;
  private seed: number;

  constructor(config: LSTMConfig) {
    this.inputSize = config.inputSize;
    this.hiddenSize = config.hiddenSize;
    this.outputSize = config.outputSize;
    this.concatSize = this.hiddenSize + this.inputSize;
    this.outputActivation = config.outputActivation ?? 'softmax';
    this.lossName = config.loss ?? (this.outputActivation === 'softmax' ? 'cross_entropy' : 'mse');
    this.taskMode = config.taskMode ?? 'many_to_one';
    this.optimizer = config.optimizer ?? 'adam';
    this.clipGradNorm = config.clipGradNorm ?? 5.0;
    this.forgetBias = config.forgetBias ?? 1.0;
    this.seed = config.seed ?? 202;
    this.rng = createRng(this.seed);

    this.Wf = createMatrix(this.hiddenSize, this.concatSize);
    this.bf = zeros(this.hiddenSize);
    this.Wi = createMatrix(this.hiddenSize, this.concatSize);
    this.bi = zeros(this.hiddenSize);
    this.Wg = createMatrix(this.hiddenSize, this.concatSize);
    this.bg = zeros(this.hiddenSize);
    this.Wo = createMatrix(this.hiddenSize, this.concatSize);
    this.bo = zeros(this.hiddenSize);
    this.Why = createMatrix(this.outputSize, this.hiddenSize);
    this.by = zeros(this.outputSize);

    this.gradWf = createMatrix(this.hiddenSize, this.concatSize);
    this.gradBf = zeros(this.hiddenSize);
    this.gradWi = createMatrix(this.hiddenSize, this.concatSize);
    this.gradBi = zeros(this.hiddenSize);
    this.gradWg = createMatrix(this.hiddenSize, this.concatSize);
    this.gradBg = zeros(this.hiddenSize);
    this.gradWo = createMatrix(this.hiddenSize, this.concatSize);
    this.gradBo = zeros(this.hiddenSize);
    this.gradWhy = createMatrix(this.outputSize, this.hiddenSize);
    this.gradBy = zeros(this.outputSize);

    this.initWeights(this.seed);
  }

  private namedParams(): Array<{ key: string; param: Float32Array; grad: Float32Array }> {
    return [
      { key: 'Wf', param: this.Wf.data, grad: this.gradWf.data },
      { key: 'bf', param: this.bf, grad: this.gradBf },
      { key: 'Wi', param: this.Wi.data, grad: this.gradWi.data },
      { key: 'bi', param: this.bi, grad: this.gradBi },
      { key: 'Wg', param: this.Wg.data, grad: this.gradWg.data },
      { key: 'bg', param: this.bg, grad: this.gradBg },
      { key: 'Wo', param: this.Wo.data, grad: this.gradWo.data },
      { key: 'bo', param: this.bo, grad: this.gradBo },
      { key: 'Why', param: this.Why.data, grad: this.gradWhy.data },
      { key: 'by', param: this.by, grad: this.gradBy },
    ];
  }

  private initWeights(seed: number): void {
    this.rng = createRng(seed);
    this.Wf = xavierInit(this.hiddenSize, this.concatSize, this.rng, 1.0);
    this.bf.fill(this.forgetBias); // Start forget gate open so memory persists across time
    this.Wi = xavierInit(this.hiddenSize, this.concatSize, this.rng, 1.0);
    this.bi.fill(0);
    this.Wg = xavierInit(this.hiddenSize, this.concatSize, this.rng, 1.0);
    this.bg.fill(0);
    this.Wo = xavierInit(this.hiddenSize, this.concatSize, this.rng, 1.0);
    this.bo.fill(0);
    this.Why = xavierInit(this.outputSize, this.hiddenSize, this.rng, 1.0);
    this.by.fill(0);

    this.adamState = {};
    for (const { key, param } of this.namedParams()) {
      this.adamState[key] = { m: zeros(param.length), v: zeros(param.length) };
    }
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
    return this.namedParams().reduce((sum, p) => sum + p.param.length, 0);
  }

  getSnapshots(): LayerSnapshot[] {
    const last = this.cache[this.cache.length - 1];
    return [
      {
        layerId: 'lstm-forget',
        type: 'lstm',
        rows: this.hiddenSize,
        cols: this.concatSize,
        weights: to2DArray(this.Wf, TRACE_MAX, TRACE_MAX),
        biases: copyToNumberArray(this.bf, TRACE_MAX),
        lastActivation: last ? copyToNumberArray(last.f, TRACE_MAX) : [],
        lastGradNorm: last ? vecNorm(last.df) : 0,
      },
      {
        layerId: 'lstm-input',
        type: 'lstm',
        rows: this.hiddenSize,
        cols: this.concatSize,
        weights: to2DArray(this.Wi, TRACE_MAX, TRACE_MAX),
        biases: copyToNumberArray(this.bi, TRACE_MAX),
        lastActivation: last ? copyToNumberArray(last.i, TRACE_MAX) : [],
        lastGradNorm: last ? vecNorm(last.di) : 0,
      },
      {
        layerId: 'lstm-output',
        type: 'lstm',
        rows: this.hiddenSize,
        cols: this.concatSize,
        weights: to2DArray(this.Wo, TRACE_MAX, TRACE_MAX),
        biases: copyToNumberArray(this.bo, TRACE_MAX),
        lastActivation: last ? copyToNumberArray(last.o, TRACE_MAX) : [],
        lastGradNorm: last ? vecNorm(last.do) : 0,
      },
    ];
  }

  zeroGrad(): void {
    for (const { grad } of this.namedParams()) {
      grad.fill(0);
    }
  }

  forward(sequence: number[][]): number[][] {
    const T = sequence.length;
    this.cache = [];
    let hPrev = zeros(this.hiddenSize);
    let cPrev = zeros(this.hiddenSize);
    const outputs: number[][] = [];

    for (let t = 0; t < T; t++) {
      const x = new Float32Array(this.inputSize);
      for (let k = 0; k < this.inputSize; k++) x[k] = sequence[t][k];
      const concat = concatVec(hPrev, x);

      const f = zeros(this.hiddenSize);
      const i = zeros(this.hiddenSize);
      const g = zeros(this.hiddenSize);
      const o = zeros(this.hiddenSize);

      matVecMulAdd(this.Wf, concat, this.bf, f);
      matVecMulAdd(this.Wi, concat, this.bi, i);
      matVecMulAdd(this.Wg, concat, this.bg, g);
      matVecMulAdd(this.Wo, concat, this.bo, o);

      const c = zeros(this.hiddenSize);
      const tc = zeros(this.hiddenSize);
      const h = zeros(this.hiddenSize);

      for (let j = 0; j < this.hiddenSize; j++) {
        f[j] = sigmoid(f[j]);
        i[j] = sigmoid(i[j]);
        g[j] = tanhAct(g[j]);
        o[j] = sigmoid(o[j]);
        c[j] = f[j] * cPrev[j] + i[j] * g[j];
        tc[j] = tanhAct(c[j]);
        h[j] = o[j] * tc[j];
      }

      const zY = zeros(this.outputSize);
      matVecMulAdd(this.Why, h, this.by, zY);
      const y = applyActivation(this.outputActivation, zY);

      this.cache.push({
        t,
        x,
        hPrev,
        cPrev,
        concat,
        f,
        i,
        g,
        o,
        c,
        tc,
        h,
        zY,
        y,
        dY: zeros(this.outputSize),
        dH: zeros(this.hiddenSize),
        dC: zeros(this.hiddenSize),
        df: zeros(this.hiddenSize),
        di: zeros(this.hiddenSize),
        dg: zeros(this.hiddenSize),
        do: zeros(this.hiddenSize),
        dX: zeros(this.inputSize),
      });

      outputs.push(copyToNumberArray(y));
      hPrev = h;
      cPrev = c;
    }

    return outputs;
  }

  backward(targets: number[][], accumulate = true): number {
    const T = this.cache.length;
    if (T === 0) return 0;

    let totalLoss = 0;
    let dhNext = zeros(this.hiddenSize);
    let dcNext = zeros(this.hiddenSize);
    const denom = this.taskMode === 'many_to_many' ? Math.max(1, T) : 1;

    for (let t = T - 1; t >= 0; t--) {
      const s = this.cache[t];
      s.dY.fill(0);

      const isSupervised =
        this.taskMode === 'many_to_many' || (this.taskMode === 'many_to_one' && t === T - 1);

      if (isSupervised) {
        const target =
          this.taskMode === 'many_to_one' ? targets[targets.length - 1] : targets[t];
        totalLoss += computeLoss(this.lossName, s.y, target) / denom;
        const dY = computeOutputPreActivationGrad(
          this.lossName,
          this.outputActivation,
          s.y,
          s.zY,
          target,
        );
        for (let k = 0; k < this.outputSize; k++) {
          s.dY[k] = dY[k] / denom;
        }
        if (accumulate) {
          outerAccum(this.gradWhy, s.dY, s.h, 1);
          for (let k = 0; k < this.outputSize; k++) {
            this.gradBy[k] += s.dY[k];
          }
        }
      }

      // dL/dh_t
      s.dH.set(dhNext);
      if (isSupervised) {
        matTransposeVecAccum(this.Why, s.dY, s.dH);
      }

      // Backprop through output gate and cell state conveyor
      for (let j = 0; j < this.hiddenSize; j++) {
        const doRaw = s.dH[j] * s.tc[j];
        s.do[j] = doRaw * s.o[j] * (1 - s.o[j]);

        const dcFromH = s.dH[j] * s.o[j] * (1 - s.tc[j] * s.tc[j]);
        s.dC[j] = dcFromH + dcNext[j];

        s.df[j] = s.dC[j] * s.cPrev[j] * s.f[j] * (1 - s.f[j]);
        s.di[j] = s.dC[j] * s.g[j] * s.i[j] * (1 - s.i[j]);
        s.dg[j] = s.dC[j] * s.i[j] * (1 - s.g[j] * s.g[j]);
      }

      if (accumulate) {
        outerAccum(this.gradWf, s.df, s.concat, 1);
        outerAccum(this.gradWi, s.di, s.concat, 1);
        outerAccum(this.gradWg, s.dg, s.concat, 1);
        outerAccum(this.gradWo, s.do, s.concat, 1);
        for (let j = 0; j < this.hiddenSize; j++) {
          this.gradBf[j] += s.df[j];
          this.gradBi[j] += s.di[j];
          this.gradBg[j] += s.dg[j];
          this.gradBo[j] += s.do[j];
        }
      }

      // Gradient with respect to [h_{t-1}, x_t]
      const dConcat = zeros(this.concatSize);
      matTransposeVecAccum(this.Wf, s.df, dConcat);
      matTransposeVecAccum(this.Wi, s.di, dConcat);
      matTransposeVecAccum(this.Wg, s.dg, dConcat);
      matTransposeVecAccum(this.Wo, s.do, dConcat);

      const newDhNext = zeros(this.hiddenSize);
      for (let j = 0; j < this.hiddenSize; j++) newDhNext[j] = dConcat[j];
      for (let k = 0; k < this.inputSize; k++) s.dX[k] = dConcat[this.hiddenSize + k];

      // Cell state gradient highway: additive path scaled ONLY by forget gate f_t!
      const newDcNext = zeros(this.hiddenSize);
      for (let j = 0; j < this.hiddenSize; j++) {
        newDcNext[j] = s.dC[j] * s.f[j];
      }

      dhNext = newDhNext;
      dcNext = newDcNext;
    }

    return totalLoss;
  }

  applyUpdate(learningRate: number, batchSize: number): void {
    const invBatch = 1 / Math.max(1, batchSize);
    const params = this.namedParams();
    if (this.clipGradNorm > 0) {
      for (const { grad } of params) {
        clipInPlace(grad, this.clipGradNorm * batchSize);
      }
    }

    if (this.optimizer === 'adam') {
      this.adamStep += 1;
      const beta1 = 0.9;
      const beta2 = 0.999;
      const eps = 1e-8;
      const b1Corr = 1 - Math.pow(beta1, this.adamStep);
      const b2Corr = 1 - Math.pow(beta2, this.adamStep);
      for (const { key, param, grad } of params) {
        const st = this.adamState[key];
        for (let i = 0; i < param.length; i++) {
          const g = grad[i] * invBatch;
          st.m[i] = beta1 * st.m[i] + (1 - beta1) * g;
          st.v[i] = beta2 * st.v[i] + (1 - beta2) * g * g;
          param[i] -= (learningRate * (st.m[i] / b1Corr)) / (Math.sqrt(st.v[i] / b2Corr) + eps);
        }
      }
    } else {
      for (const { param, grad } of params) {
        for (let i = 0; i < param.length; i++) {
          param[i] -= learningRate * grad[i] * invBatch;
        }
      }
    }
    this.zeroGrad();
  }

  private avg(arr: ArrayLike<number>): number {
    let sum = 0;
    for (let i = 0; i < arr.length; i++) sum += arr[i];
    return sum / Math.max(1, arr.length);
  }

  async *forwardSteps(sequence: number[][]): AsyncGenerator<StepTrace> {
    this.forward(sequence);
    for (let t = 0; t < this.cache.length; t++) {
      const s = this.cache[t];
      yield {
        layerId: `lstm-t${t}`,
        layerType: 'lstm',
        phase: 'forward',
        stepIndex: t,
        label: `LSTM t = ${t}`,
        inputs: copyToNumberArray(s.x, TRACE_MAX),
        weights: to2DArray(this.Wf, TRACE_MAX, TRACE_MAX),
        biases: copyToNumberArray(this.bf, TRACE_MAX),
        preActivations: copyToNumberArray(s.c, TRACE_MAX),
        activations: copyToNumberArray(s.h, TRACE_MAX),
        prediction: copyToNumberArray(s.y, TRACE_MAX),
        gateValues: {
          forget: copyToNumberArray(s.f, TRACE_MAX),
          input: copyToNumberArray(s.i, TRACE_MAX),
          output: copyToNumberArray(s.o, TRACE_MAX),
          candidate: copyToNumberArray(s.g, TRACE_MAX),
          cell: copyToNumberArray(s.c, TRACE_MAX),
          prevCell: copyToNumberArray(s.cPrev, TRACE_MAX),
          prevHidden: copyToNumberArray(s.hPrev, TRACE_MAX),
        },
        narration: `t=${t}: forget f=${this.avg(s.f).toFixed(2)}, input i=${this.avg(s.i).toFixed(2)}, output o=${this.avg(s.o).toFixed(2)} — cell conveyor c̄=${this.avg(s.c).toFixed(2)}.`,
        formula: `c_{${t}} = f_{${t}} \\odot c_{${t - 1}} + i_{${t}} \\odot \\tilde{c}_{${t}}, \\quad h_{${t}} = o_{${t}} \\odot \\tanh(c_{${t}})`,
        meta: { t, seqLen: this.cache.length },
      };
    }
  }

  async *backwardSteps(targets: number[][], accumulate = false): AsyncGenerator<StepTrace> {
    const loss = this.backward(targets, accumulate);
    for (let t = this.cache.length - 1; t >= 0; t--) {
      const s = this.cache[t];
      const hNorm = vecNorm(s.dH);
      const cNorm = vecNorm(s.dC);
      yield {
        layerId: `lstm-t${t}`,
        layerType: 'lstm',
        phase: 'backward',
        stepIndex: t,
        label: `BPTT t = ${t}`,
        inputs: copyToNumberArray(s.x, TRACE_MAX),
        weights: to2DArray(this.Wf, TRACE_MAX, TRACE_MAX),
        preActivations: copyToNumberArray(s.c, TRACE_MAX),
        activations: copyToNumberArray(s.h, TRACE_MAX),
        gradients: copyToNumberArray(s.dH, TRACE_MAX),
        inputGradients: copyToNumberArray(s.dX, TRACE_MAX),
        gradNorm: hNorm,
        cellGradNorm: cNorm,
        loss,
        gateValues: {
          forget: copyToNumberArray(s.f, TRACE_MAX),
          input: copyToNumberArray(s.i, TRACE_MAX),
          output: copyToNumberArray(s.o, TRACE_MAX),
          candidate: copyToNumberArray(s.g, TRACE_MAX),
          cell: copyToNumberArray(s.c, TRACE_MAX),
          prevCell: copyToNumberArray(s.cPrev, TRACE_MAX),
        },
        gateGradients: {
          df: copyToNumberArray(s.df, TRACE_MAX),
          di: copyToNumberArray(s.di, TRACE_MAX),
          dg: copyToNumberArray(s.dg, TRACE_MAX),
          do: copyToNumberArray(s.do, TRACE_MAX),
          dc: copyToNumberArray(s.dC, TRACE_MAX),
          dh: copyToNumberArray(s.dH, TRACE_MAX),
        },
        narration: `BPTT t=${t}: cell highway gradient ||∂L/∂c_${t}|| = ${cNorm.toFixed(4)} survives because f_${t}≈${this.avg(s.f).toFixed(2)}.`,
        formula: `\\frac{\\partial \\mathcal{L}}{\\partial c_{${t - 1}}} = \\frac{\\partial \\mathcal{L}}{\\partial c_{${t}}} \\odot f_{${t}}`,
        meta: { t, seqLen: this.cache.length },
      };
    }
  }

  traceSample(sequence: number[][], targets: number[][], learningRate: number): SampleTrace {
    const outputs = this.forward(sequence);
    const loss = this.backward(targets, false);
    const finalPred = outputs[outputs.length - 1] ?? [];
    const finalTarget = targets[targets.length - 1] ?? [];

    const forwardSteps: StepTrace[] = this.cache.map((s, t) => ({
      layerId: `lstm-t${t}`,
      layerType: 'lstm',
      phase: 'forward',
      stepIndex: t,
      label: `t = ${t}`,
      inputs: copyToNumberArray(s.x, TRACE_MAX),
      weights: to2DArray(this.Wf, TRACE_MAX, TRACE_MAX),
      biases: copyToNumberArray(this.bf, TRACE_MAX),
      preActivations: copyToNumberArray(s.c, TRACE_MAX),
      activations: copyToNumberArray(s.h, TRACE_MAX),
      prediction: copyToNumberArray(s.y, TRACE_MAX),
      gateValues: {
        forget: copyToNumberArray(s.f, TRACE_MAX),
        input: copyToNumberArray(s.i, TRACE_MAX),
        output: copyToNumberArray(s.o, TRACE_MAX),
        candidate: copyToNumberArray(s.g, TRACE_MAX),
        cell: copyToNumberArray(s.c, TRACE_MAX),
        prevCell: copyToNumberArray(s.cPrev, TRACE_MAX),
        prevHidden: copyToNumberArray(s.hPrev, TRACE_MAX),
      },
      narration: `t=${t}: gates f=${this.avg(s.f).toFixed(2)}, i=${this.avg(s.i).toFixed(2)}, o=${this.avg(s.o).toFixed(2)} update the cell conveyor c̄=${this.avg(s.c).toFixed(2)}.`,
      formula: `c_{${t}} = f_{${t}} \\odot c_{${t - 1}} + i_{${t}} \\odot \\tilde{c}_{${t}}, \\quad h_{${t}} = o_{${t}} \\odot \\tanh(c_{${t}})`,
      meta: { t, seqLen: this.cache.length },
    }));

    const backwardSteps: StepTrace[] = [];
    for (let t = this.cache.length - 1; t >= 0; t--) {
      const s = this.cache[t];
      const hNorm = vecNorm(s.dH);
      const cNorm = vecNorm(s.dC);
      backwardSteps.push({
        layerId: `lstm-t${t}`,
        layerType: 'lstm',
        phase: 'backward',
        stepIndex: t,
        label: `BPTT t = ${t}`,
        inputs: copyToNumberArray(s.x, TRACE_MAX),
        weights: to2DArray(this.Wf, TRACE_MAX, TRACE_MAX),
        preActivations: copyToNumberArray(s.c, TRACE_MAX),
        activations: copyToNumberArray(s.h, TRACE_MAX),
        gradients: copyToNumberArray(s.dH, TRACE_MAX),
        inputGradients: copyToNumberArray(s.dX, TRACE_MAX),
        gradNorm: hNorm,
        cellGradNorm: cNorm,
        loss,
        gateValues: {
          forget: copyToNumberArray(s.f, TRACE_MAX),
          input: copyToNumberArray(s.i, TRACE_MAX),
          output: copyToNumberArray(s.o, TRACE_MAX),
          candidate: copyToNumberArray(s.g, TRACE_MAX),
          cell: copyToNumberArray(s.c, TRACE_MAX),
          prevCell: copyToNumberArray(s.cPrev, TRACE_MAX),
        },
        gateGradients: {
          df: copyToNumberArray(s.df, TRACE_MAX),
          di: copyToNumberArray(s.di, TRACE_MAX),
          dg: copyToNumberArray(s.dg, TRACE_MAX),
          do: copyToNumberArray(s.do, TRACE_MAX),
          dc: copyToNumberArray(s.dC, TRACE_MAX),
          dh: copyToNumberArray(s.dH, TRACE_MAX),
        },
        narration: `BPTT t=${t}: cell highway gradient ||∂L/∂c_${t}|| = ${cNorm.toFixed(4)} flows straight back through f_${t}≈${this.avg(s.f).toFixed(2)}.`,
        formula: `\\frac{\\partial \\mathcal{L}}{\\partial c_{${t - 1}}} = \\frac{\\partial \\mathcal{L}}{\\partial c_{${t}}} \\odot f_{${t}}`,
        meta: { t, seqLen: this.cache.length },
      });
    }

    const updateSteps: StepTrace[] = [
      {
        layerId: 'lstm-update',
        layerType: 'lstm',
        phase: 'update',
        stepIndex: this.cache.length,
        label: 'Gate Weight Update',
        inputs: [],
        weights: to2DArray(this.Wf, TRACE_MAX, TRACE_MAX),
        preActivations: [],
        activations: copyToNumberArray(this.cache[this.cache.length - 1]?.h ?? [], TRACE_MAX),
        gradNorm: vecNorm(this.cache[this.cache.length - 1]?.dH ?? []),
        cellGradNorm: vecNorm(this.cache[this.cache.length - 1]?.dC ?? []),
        narration: `Updated all four gate matrices (W_f, W_i, W_g, W_o) and output projection with η = ${learningRate}.`,
        formula: `W_{\\text{gate}} \\leftarrow W_{\\text{gate}} - ${learningRate} \\cdot \\frac{\\partial \\mathcal{L}}{\\partial W_{\\text{gate}}}`,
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
    const cellGradNorms = this.cache.map((s) => vecNorm(s.dC));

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
      cellGradNorms,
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
