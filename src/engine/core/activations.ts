import type { ActivationName, LossName } from '../types';

const EPS = 1e-7;

export function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

export function sigmoidDerivFromOutput(y: number): number {
  return y * (1 - y);
}

export function sigmoidDeriv(z: number): number {
  const y = sigmoid(z);
  return y * (1 - y);
}

export function tanhAct(x: number): number {
  return Math.tanh(x);
}

export function tanhDerivFromOutput(y: number): number {
  return 1 - y * y;
}

export function tanhDeriv(z: number): number {
  const y = Math.tanh(z);
  return 1 - y * y;
}

export function relu(x: number): number {
  return x > 0 ? x : 0;
}

export function reluDeriv(z: number): number {
  return z > 0 ? 1 : 0;
}

export function linear(x: number): number {
  return x;
}

export function linearDeriv(): number {
  return 1;
}

/** Numerically stable softmax */
export function softmax(zs: ArrayLike<number>, out?: Float32Array): Float32Array {
  const res = out ?? new Float32Array(zs.length);
  let maxVal = -Infinity;
  for (let i = 0; i < zs.length; i++) {
    if (zs[i] > maxVal) maxVal = zs[i];
  }
  let sum = 0;
  for (let i = 0; i < zs.length; i++) {
    const e = Math.exp(zs[i] - maxVal);
    res[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 1 / Math.max(1, zs.length);
  for (let i = 0; i < zs.length; i++) {
    res[i] *= inv;
  }
  return res;
}

export function applyActivation(
  name: ActivationName,
  zs: ArrayLike<number>,
  out?: Float32Array,
): Float32Array {
  const res = out ?? new Float32Array(zs.length);
  if (name === 'softmax') {
    return softmax(zs, res);
  }
  for (let i = 0; i < zs.length; i++) {
    const z = zs[i];
    switch (name) {
      case 'sigmoid':
        res[i] = sigmoid(z);
        break;
      case 'tanh':
        res[i] = tanhAct(z);
        break;
      case 'relu':
        res[i] = relu(z);
        break;
      case 'linear':
      default:
        res[i] = z;
        break;
    }
  }
  return res;
}

export function applyActivationDeriv(
  name: ActivationName,
  zs: ArrayLike<number>,
  as: ArrayLike<number>,
  i: number,
): number {
  switch (name) {
    case 'sigmoid':
      return sigmoidDerivFromOutput(as[i]);
    case 'tanh':
      return tanhDerivFromOutput(as[i]);
    case 'relu':
      return reluDeriv(zs[i]);
    case 'linear':
    default:
      return 1;
  }
}

export function computeLoss(
  lossName: LossName,
  pred: ArrayLike<number>,
  target: ArrayLike<number>,
): number {
  const n = pred.length;
  if (lossName === 'mse') {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const diff = pred[i] - target[i];
      sum += 0.5 * diff * diff;
    }
    return sum;
  }
  if (lossName === 'bce') {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const p = Math.min(1 - EPS, Math.max(EPS, pred[i]));
      const y = target[i];
      sum += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    }
    return sum / Math.max(1, n);
  }
  // cross_entropy
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.min(1 - EPS, Math.max(EPS, pred[i]));
    sum += -target[i] * Math.log(p);
  }
  return sum;
}

/**
 * Returns dL/dz directly when output layer pairs cleanly with its canonical loss:
 * - softmax + cross_entropy => dL/dz = p - y
 * - sigmoid + bce => dL/dz = (p - y) / n
 * - otherwise returns dL/da and caller multiplies by activation derivative.
 */
export function computeOutputPreActivationGrad(
  lossName: LossName,
  outputActivation: ActivationName,
  pred: ArrayLike<number>,
  z: ArrayLike<number>,
  target: ArrayLike<number>,
  out?: Float32Array,
): Float32Array {
  const n = pred.length;
  const dz = out ?? new Float32Array(n);

  if (lossName === 'cross_entropy' && outputActivation === 'softmax') {
    for (let i = 0; i < n; i++) {
      dz[i] = pred[i] - target[i];
    }
    return dz;
  }

  if (lossName === 'bce' && outputActivation === 'sigmoid') {
    const inv = 1 / Math.max(1, n);
    for (let i = 0; i < n; i++) {
      dz[i] = (pred[i] - target[i]) * inv;
    }
    return dz;
  }

  if (lossName === 'mse') {
    for (let i = 0; i < n; i++) {
      const dLda = pred[i] - target[i];
      if (outputActivation === 'softmax') {
        // Full Jacobian-vector product for softmax + MSE:
        // dL/dz_i = p_i * (dL/da_i - sum_j p_j * dL/da_j)
        let dot = 0;
        for (let j = 0; j < n; j++) {
          dot += pred[j] * (pred[j] - target[j]);
        }
        dz[i] = pred[i] * (dLda - dot);
      } else {
        dz[i] = dLda * applyActivationDeriv(outputActivation, z, pred, i);
      }
    }
    return dz;
  }

  // General fallback for bce or cross_entropy with arbitrary activation
  for (let i = 0; i < n; i++) {
    const p = Math.min(1 - EPS, Math.max(EPS, pred[i]));
    let dLda = 0;
    if (lossName === 'bce') {
      dLda = (-(target[i] / p) + (1 - target[i]) / (1 - p)) / Math.max(1, n);
    } else {
      dLda = -target[i] / p;
    }
    if (outputActivation === 'softmax') {
      let dot = 0;
      for (let j = 0; j < n; j++) {
        const pj = Math.min(1 - EPS, Math.max(EPS, pred[j]));
        const dj =
          lossName === 'bce'
            ? (-(target[j] / pj) + (1 - target[j]) / (1 - pj)) / Math.max(1, n)
            : -target[j] / pj;
        dot += pj * dj;
      }
      dz[i] = p * (dLda - dot);
    } else {
      dz[i] = dLda * applyActivationDeriv(outputActivation, z, pred, i);
    }
  }
  return dz;
}

export function activationFormula(name: ActivationName): string {
  switch (name) {
    case 'sigmoid':
      return '\\sigma(z) = \\frac{1}{1 + e^{-z}}';
    case 'tanh':
      return '\\tanh(z) = \\frac{e^z - e^{-z}}{e^z + e^{-z}}';
    case 'relu':
      return '\\text{ReLU}(z) = \\max(0, z)';
    case 'softmax':
      return '\\text{softmax}(z)_i = \\frac{e^{z_i}}{\\sum_j e^{z_j}}';
    case 'linear':
    default:
      return 'a = z';
  }
}

export function activationSymbol(name: ActivationName): string {
  switch (name) {
    case 'sigmoid':
      return '\\sigma';
    case 'tanh':
      return '\\tanh';
    case 'relu':
      return '\\text{ReLU}';
    case 'softmax':
      return '\\text{softmax}';
    case 'linear':
    default:
      return 'I';
  }
}
