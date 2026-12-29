import {
  activationSymbol,
  applyActivation,
  applyActivationDeriv,
} from '../core/activations';
import {
  copyToNumberArray,
  createMatrix,
  heInit,
  matTransposeVecAccum,
  matVecMulAdd,
  outerAccum,
  to2DArray,
  vecNorm,
  xavierInit,
  zeros,
  type Matrix,
} from '../core/matrix';
import type { Rng } from '../core/random';
import type { ActivationName, LayerSnapshot, StepTrace } from '../types';

const TRACE_MAX_NEURONS = 16;

export class DenseLayer {
  readonly layerId: string;
  readonly inSize: number;
  readonly outSize: number;
  readonly activation: ActivationName;
  readonly isOutput: boolean;

  weights: Matrix;
  biases: Float32Array;

  // Accumulated gradients for the current mini-batch
  gradW: Matrix;
  gradB: Float32Array;

  // Last single-sample forward/backward cache for inspection & tracing
  lastInput: Float32Array;
  lastZ: Float32Array;
  lastA: Float32Array;
  lastDZ: Float32Array;
  lastDX: Float32Array;
  lastSampleGradW: Matrix;
  lastSampleGradB: Float32Array;

  // Optional Adam optimizer moments (used when optimizer === 'adam')
  private mW: Matrix;
  private vW: Matrix;
  private mB: Float32Array;
  private vB: Float32Array;
  private adamStep = 0;

  constructor(
    layerId: string,
    inSize: number,
    outSize: number,
    activation: ActivationName,
    rng: Rng,
    isOutput = false,
  ) {
    this.layerId = layerId;
    this.inSize = inSize;
    this.outSize = outSize;
    this.activation = activation;
    this.isOutput = isOutput;

    this.weights =
      activation === 'relu'
        ? heInit(outSize, inSize, rng)
        : xavierInit(outSize, inSize, rng, activation === 'tanh' ? 1.2 : 1.0);
    this.biases = zeros(outSize);

    this.gradW = createMatrix(outSize, inSize);
    this.gradB = zeros(outSize);

    this.lastInput = zeros(inSize);
    this.lastZ = zeros(outSize);
    this.lastA = zeros(outSize);
    this.lastDZ = zeros(outSize);
    this.lastDX = zeros(inSize);
    this.lastSampleGradW = createMatrix(outSize, inSize);
    this.lastSampleGradB = zeros(outSize);

    this.mW = createMatrix(outSize, inSize);
    this.vW = createMatrix(outSize, inSize);
    this.mB = zeros(outSize);
    this.vB = zeros(outSize);
  }

  forward(input: ArrayLike<number>): Float32Array {
    for (let i = 0; i < this.inSize; i++) {
      this.lastInput[i] = input[i];
    }
    matVecMulAdd(this.weights, this.lastInput, this.biases, this.lastZ);
    applyActivation(this.activation, this.lastZ, this.lastA);
    return this.lastA;
  }

  /**
   * Backward pass given dL/dz directly (used by output layer with fused loss+activation grad).
   * Returns dL/dx for the previous layer.
   */
  backwardFromDZ(dZ: ArrayLike<number>, accumulate = true): Float32Array {
    for (let r = 0; r < this.outSize; r++) {
      this.lastDZ[r] = dZ[r];
    }

    this.lastSampleGradW.data.fill(0);
    outerAccum(this.lastSampleGradW, this.lastDZ, this.lastInput, 1);
    for (let r = 0; r < this.outSize; r++) {
      this.lastSampleGradB[r] = this.lastDZ[r];
    }

    if (accumulate) {
      for (let i = 0; i < this.gradW.data.length; i++) {
        this.gradW.data[i] += this.lastSampleGradW.data[i];
      }
      for (let r = 0; r < this.outSize; r++) {
        this.gradB[r] += this.lastSampleGradB[r];
      }
    }

    this.lastDX.fill(0);
    matTransposeVecAccum(this.weights, this.lastDZ, this.lastDX);
    return this.lastDX;
  }

  /**
   * Backward pass given dL/da (used by hidden layers).
   * Computes dL/dz = dL/da * act'(z, a), accumulates dL/dW and dL/db, and returns dL/dx.
   */
  backward(dA: ArrayLike<number>, accumulate = true): Float32Array {
    const dZ = this.lastDZ;
    for (let r = 0; r < this.outSize; r++) {
      dZ[r] = dA[r] * applyActivationDeriv(this.activation, this.lastZ, this.lastA, r);
    }
    return this.backwardFromDZ(dZ, accumulate);
  }

  zeroGrad(): void {
    this.gradW.data.fill(0);
    this.gradB.fill(0);
  }

  applyUpdate(learningRate: number, batchSize: number, optimizer: 'sgd' | 'adam' = 'sgd'): void {
    const invBatch = 1 / Math.max(1, batchSize);
    if (optimizer === 'adam') {
      this.adamStep += 1;
      const beta1 = 0.9;
      const beta2 = 0.999;
      const eps = 1e-8;
      const b1Corr = 1 - Math.pow(beta1, this.adamStep);
      const b2Corr = 1 - Math.pow(beta2, this.adamStep);
      for (let i = 0; i < this.weights.data.length; i++) {
        const g = this.gradW.data[i] * invBatch;
        this.mW.data[i] = beta1 * this.mW.data[i] + (1 - beta1) * g;
        this.vW.data[i] = beta2 * this.vW.data[i] + (1 - beta2) * g * g;
        const mHat = this.mW.data[i] / b1Corr;
        const vHat = this.vW.data[i] / b2Corr;
        this.weights.data[i] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
      }
      for (let r = 0; r < this.outSize; r++) {
        const g = this.gradB[r] * invBatch;
        this.mB[r] = beta1 * this.mB[r] + (1 - beta1) * g;
        this.vB[r] = beta2 * this.vB[r] + (1 - beta2) * g * g;
        const mHat = this.mB[r] / b1Corr;
        const vHat = this.vB[r] / b2Corr;
        this.biases[r] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
      }
    } else {
      for (let i = 0; i < this.weights.data.length; i++) {
        this.weights.data[i] -= learningRate * this.gradW.data[i] * invBatch;
      }
      for (let r = 0; r < this.outSize; r++) {
        this.biases[r] -= learningRate * this.gradB[r] * invBatch;
      }
    }
    this.zeroGrad();
  }

  getParameterCount(): number {
    return this.weights.data.length + this.biases.length;
  }

  toSnapshot(): LayerSnapshot {
    return {
      layerId: this.layerId,
      type: 'dense',
      rows: this.outSize,
      cols: this.inSize,
      weights: to2DArray(this.weights, TRACE_MAX_NEURONS, TRACE_MAX_NEURONS),
      biases: copyToNumberArray(this.biases, TRACE_MAX_NEURONS),
      lastActivation: copyToNumberArray(this.lastA, TRACE_MAX_NEURONS),
      lastGradNorm: vecNorm(this.lastDZ),
    };
  }

  createForwardTrace(layerIndex: number): StepTrace {
    const sym = activationSymbol(this.activation);
    const label = this.isOutput ? 'Output Layer' : `Hidden Layer ${layerIndex}`;
    const z0 = this.lastZ[0] ?? 0;
    const a0 = this.lastA[0] ?? 0;
    return {
      layerId: this.layerId,
      layerType: this.isOutput ? 'output' : 'dense',
      phase: 'forward',
      stepIndex: layerIndex,
      label,
      inputs: copyToNumberArray(this.lastInput, TRACE_MAX_NEURONS),
      weights: to2DArray(this.weights, TRACE_MAX_NEURONS, TRACE_MAX_NEURONS),
      biases: copyToNumberArray(this.biases, TRACE_MAX_NEURONS),
      preActivations: copyToNumberArray(this.lastZ, TRACE_MAX_NEURONS),
      activations: copyToNumberArray(this.lastA, TRACE_MAX_NEURONS),
      activation: this.activation,
      narration: `${label}: computed weighted sums z = Wx + b (z₀=${z0.toFixed(2)}), then applied ${this.activation} (a₀=${a0.toFixed(2)}).`,
      formula: `z^{(${layerIndex})} = W^{(${layerIndex})} a^{(${layerIndex - 1})} + b^{(${layerIndex})}, \\quad a^{(${layerIndex})} = ${sym}(z^{(${layerIndex})})`,
      meta: {
        inSize: this.inSize,
        outSize: this.outSize,
      },
    };
  }

  createBackwardTrace(layerIndex: number, loss?: number): StepTrace {
    const label = this.isOutput ? 'Output Layer' : `Hidden Layer ${layerIndex}`;
    const gradNorm = vecNorm(this.lastDZ);
    const formula = this.isOutput
      ? `\\delta^{(${layerIndex})} = \\frac{\\partial \\mathcal{L}}{\\partial z^{(${layerIndex})}}, \\quad \\frac{\\partial \\mathcal{L}}{\\partial W} = \\delta^{(${layerIndex})} (a^{(${layerIndex - 1})})^\\top`
      : `\\delta^{(${layerIndex})} = \\big((W^{(${layerIndex + 1})})^\\top \\delta^{(${layerIndex + 1})}\\big) \\odot ${activationSymbol(this.activation)}'(z^{(${layerIndex})})`;
    return {
      layerId: this.layerId,
      layerType: this.isOutput ? 'output' : 'dense',
      phase: 'backward',
      stepIndex: layerIndex,
      label,
      inputs: copyToNumberArray(this.lastInput, TRACE_MAX_NEURONS),
      weights: to2DArray(this.weights, TRACE_MAX_NEURONS, TRACE_MAX_NEURONS),
      biases: copyToNumberArray(this.biases, TRACE_MAX_NEURONS),
      preActivations: copyToNumberArray(this.lastZ, TRACE_MAX_NEURONS),
      activations: copyToNumberArray(this.lastA, TRACE_MAX_NEURONS),
      gradients: copyToNumberArray(this.lastDZ, TRACE_MAX_NEURONS),
      inputGradients: copyToNumberArray(this.lastDX, TRACE_MAX_NEURONS),
      weightGradients: to2DArray(this.lastSampleGradW, TRACE_MAX_NEURONS, TRACE_MAX_NEURONS),
      biasGradients: copyToNumberArray(this.lastSampleGradB, TRACE_MAX_NEURONS),
      gradNorm,
      loss,
      activation: this.activation,
      narration: `Backprop at ${label}: gradient magnitude ||δ|| = ${gradNorm.toFixed(4)} flows left to update W and b.`,
      formula,
      meta: {
        inSize: this.inSize,
        outSize: this.outSize,
      },
    };
  }

  createUpdateTrace(layerIndex: number, learningRate: number): StepTrace {
    const label = this.isOutput ? 'Output Layer' : `Hidden Layer ${layerIndex}`;
    const gradNorm = vecNorm(this.lastDZ);
    return {
      layerId: this.layerId,
      layerType: this.isOutput ? 'output' : 'dense',
      phase: 'update',
      stepIndex: layerIndex,
      label,
      inputs: copyToNumberArray(this.lastInput, TRACE_MAX_NEURONS),
      weights: to2DArray(this.weights, TRACE_MAX_NEURONS, TRACE_MAX_NEURONS),
      biases: copyToNumberArray(this.biases, TRACE_MAX_NEURONS),
      preActivations: copyToNumberArray(this.lastZ, TRACE_MAX_NEURONS),
      activations: copyToNumberArray(this.lastA, TRACE_MAX_NEURONS),
      gradients: copyToNumberArray(this.lastDZ, TRACE_MAX_NEURONS),
      weightGradients: to2DArray(this.lastSampleGradW, TRACE_MAX_NEURONS, TRACE_MAX_NEURONS),
      biasGradients: copyToNumberArray(this.lastSampleGradB, TRACE_MAX_NEURONS),
      gradNorm,
      activation: this.activation,
      narration: `Weight update at ${label}: nudged weights opposite the gradient with η = ${learningRate}.`,
      formula: `W^{(${layerIndex})} \\leftarrow W^{(${layerIndex})} - ${learningRate} \\cdot \\frac{\\partial \\mathcal{L}}{\\partial W^{(${layerIndex})}}`,
      meta: {
        inSize: this.inSize,
        outSize: this.outSize,
        learningRate,
      },
    };
  }
}
