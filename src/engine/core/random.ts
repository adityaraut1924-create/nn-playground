/**
 * Deterministic PRNG (Mulberry32) so datasets, weight initialization,
 * and unit tests are 100% reproducible without external libraries.
 */
export interface Rng {
  next(): number; // [0, 1)
  range(min: number, max: number): number;
  gaussian(mean?: number, std?: number): number;
  int(maxExclusive: number): number;
  shuffle<T>(arr: T[]): T[];
}

export function createRng(seed = 42): Rng {
  let state = seed >>> 0;
  let spareGaussian: number | null = null;

  const next = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const gaussian = (mean = 0, std = 1): number => {
    if (spareGaussian !== null) {
      const val = spareGaussian;
      spareGaussian = null;
      return mean + std * val;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = next();
    while (v === 0) v = next();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    const z0 = mag * Math.cos(2.0 * Math.PI * v);
    const z1 = mag * Math.sin(2.0 * Math.PI * v);
    spareGaussian = z1;
    return mean + std * z0;
  };

  const range = (min: number, max: number): number => min + (max - min) * next();

  const int = (maxExclusive: number): number => Math.floor(next() * maxExclusive);

  const shuffle = <T,>(arr: T[]): T[] => {
    const copy = arr.slice();
    for (let i = copy.length - 1; i > 0; i--) {
      const j = int(i + 1);
      const tmp = copy[i];
      copy[i] = copy[j];
      copy[j] = tmp;
    }
    return copy;
  };

  return { next, range, gaussian, int, shuffle };
}
