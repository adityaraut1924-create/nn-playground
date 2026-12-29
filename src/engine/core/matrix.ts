import type { Rng } from './random';

/**
 * Tiny row-major Float32Array-backed matrix.
 * Explicitly transparent so every weight and gradient entry is directly inspectable.
 */
export interface Matrix {
  rows: number;
  cols: number;
  data: Float32Array;
}

export function createMatrix(rows: number, cols: number, initial = 0): Matrix {
  const data = new Float32Array(rows * cols);
  if (initial !== 0) data.fill(initial);
  return { rows, cols, data };
}

export function zeros(length: number): Float32Array {
  return new Float32Array(length);
}

export function matrixGet(m: Matrix, r: number, c: number): number {
  return m.data[r * m.cols + c];
}

export function matrixSet(m: Matrix, r: number, c: number, val: number): void {
  m.data[r * m.cols + c] = val;
}

export function matrixAddAt(m: Matrix, r: number, c: number, delta: number): void {
  m.data[r * m.cols + c] += delta;
}

export function cloneMatrix(m: Matrix): Matrix {
  return {
    rows: m.rows,
    cols: m.cols,
    data: new Float32Array(m.data),
  };
}

export function xavierInit(rows: number, cols: number, rng: Rng, scale = 1): Matrix {
  const limit = Math.sqrt(6 / (rows + cols)) * scale;
  const m = createMatrix(rows, cols);
  for (let i = 0; i < m.data.length; i++) {
    m.data[i] = rng.range(-limit, limit);
  }
  return m;
}

export function heInit(rows: number, cols: number, rng: Rng, scale = 1): Matrix {
  const std = Math.sqrt(2 / cols) * scale;
  const m = createMatrix(rows, cols);
  for (let i = 0; i < m.data.length; i++) {
    m.data[i] = rng.gaussian(0, std);
  }
  return m;
}

export function normalInit(rows: number, cols: number, rng: Rng, std = 0.25): Matrix {
  const m = createMatrix(rows, cols);
  for (let i = 0; i < m.data.length; i++) {
    m.data[i] = rng.gaussian(0, std);
  }
  return m;
}

export function to2DArray(m: Matrix, maxRows = m.rows, maxCols = m.cols): number[][] {
  const rows = Math.min(m.rows, maxRows);
  const cols = Math.min(m.cols, maxCols);
  const out: number[][] = new Array(rows);
  for (let r = 0; r < rows; r++) {
    const row: number[] = new Array(cols);
    const offset = r * m.cols;
    for (let c = 0; c < cols; c++) {
      row[c] = m.data[offset + c];
    }
    out[r] = row;
  }
  return out;
}

export function from2DArray(arr: number[][]): Matrix {
  const rows = arr.length;
  const cols = rows > 0 ? arr[0].length : 0;
  const m = createMatrix(rows, cols);
  for (let r = 0; r < rows; r++) {
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      m.data[offset + c] = arr[r][c];
    }
  }
  return m;
}

export function matVecMulAdd(
  m: Matrix,
  x: ArrayLike<number>,
  bias: ArrayLike<number> | null,
  out: Float32Array,
): Float32Array {
  const { rows, cols, data } = m;
  for (let r = 0; r < rows; r++) {
    let sum = bias ? bias[r] : 0;
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      sum += data[offset + c] * x[c];
    }
    out[r] = sum;
  }
  return out;
}

/** Computes out += M^T * v */
export function matTransposeVecAccum(
  m: Matrix,
  v: ArrayLike<number>,
  out: Float32Array,
): Float32Array {
  const { rows, cols, data } = m;
  for (let r = 0; r < rows; r++) {
    const vr = v[r];
    if (vr === 0) continue;
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      out[c] += data[offset + c] * vr;
    }
  }
  return out;
}

/** Accumulates outer product: target += scale * a * b^T */
export function outerAccum(
  target: Matrix,
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  scale = 1,
): void {
  const { rows, cols, data } = target;
  for (let r = 0; r < rows; r++) {
    const ar = a[r] * scale;
    if (ar === 0) continue;
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      data[offset + c] += ar * b[c];
    }
  }
}

export function vecNorm(v: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < v.length; i++) {
    sum += v[i] * v[i];
  }
  return Math.sqrt(sum);
}

export function clipInPlace(arr: Float32Array, maxNorm: number): number {
  const norm = vecNorm(arr);
  if (norm > maxNorm && norm > 0) {
    const scale = maxNorm / norm;
    for (let i = 0; i < arr.length; i++) {
      arr[i] *= scale;
    }
  }
  return norm;
}

export function copyToNumberArray(v: ArrayLike<number>, maxLen = v.length): number[] {
  const len = Math.min(v.length, maxLen);
  const out: number[] = new Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = v[i];
  }
  return out;
}

export function concatVec(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const out = new Float32Array(a.length + b.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i];
  for (let j = 0; j < b.length; j++) out[a.length + j] = b[j];
  return out;
}
