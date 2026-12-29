import { createRng } from '../engine/core/random';
import type { MLPSample } from '../engine/mlp/mlpNetwork';

export type Toy2DDatasetId = 'xor' | 'moons' | 'spiral';

export interface Toy2DDataset {
  id: Toy2DDatasetId;
  name: string;
  description: string;
  samples: MLPSample[];
}

export function generateXorDataset(count = 160, noise = 0.14, seed = 42): MLPSample[] {
  const rng = createRng(seed);
  const samples: MLPSample[] = [];
  for (let i = 0; i < count; i++) {
    const q = i % 4;
    const baseX = q === 0 || q === 2 ? -0.58 : 0.58;
    const baseY = q === 0 || q === 1 ? 0.58 : -0.58;
    const x = baseX + rng.gaussian(0, noise + 0.16);
    const y = baseY + rng.gaussian(0, noise + 0.16);
    const label = x * y >= 0 ? 1 : 0;
    samples.push({
      input: [clamp(x, -1.1, 1.1), clamp(y, -1.1, 1.1)],
      target: [label],
      label: `(${x.toFixed(2)}, ${y.toFixed(2)}) → ${label}`,
    });
  }
  return samples;
}

export function generateMoonsDataset(count = 180, noise = 0.08, seed = 101): MLPSample[] {
  const rng = createRng(seed);
  const half = Math.floor(count / 2);
  const samples: MLPSample[] = [];

  for (let i = 0; i < half; i++) {
    const theta = (Math.PI * i) / Math.max(1, half - 1);
    const x = Math.cos(theta) - 0.35 + rng.gaussian(0, noise);
    const y = Math.sin(theta) - 0.25 + rng.gaussian(0, noise);
    samples.push({
      input: [clamp(x * 0.72, -1.1, 1.1), clamp(y * 0.9, -1.1, 1.1)],
      target: [0],
      label: `Moon A (${x.toFixed(2)}, ${y.toFixed(2)})`,
    });
  }

  for (let i = 0; i < count - half; i++) {
    const theta = (Math.PI * i) / Math.max(1, count - half - 1);
    const x = 1 - Math.cos(theta) - 0.65 + rng.gaussian(0, noise);
    const y = 1 - Math.sin(theta) - 0.75 + rng.gaussian(0, noise);
    samples.push({
      input: [clamp(x * 0.72, -1.1, 1.1), clamp(y * 0.9, -1.1, 1.1)],
      target: [1],
      label: `Moon B (${x.toFixed(2)}, ${y.toFixed(2)})`,
    });
  }

  return rng.shuffle(samples);
}

export function generateSpiralDataset(count = 180, noise = 0.05, seed = 303): MLPSample[] {
  const rng = createRng(seed);
  const half = Math.floor(count / 2);
  const samples: MLPSample[] = [];

  for (let cls = 0; cls < 2; cls++) {
    const n = cls === 0 ? half : count - half;
    for (let i = 0; i < n; i++) {
      const r = (i / Math.max(1, n)) * 0.92 + 0.05;
      const t = (1.75 * i) / Math.max(1, n) * 2 * Math.PI + cls * Math.PI;
      const x = r * Math.sin(t) + rng.gaussian(0, noise);
      const y = r * Math.cos(t) + rng.gaussian(0, noise);
      samples.push({
        input: [clamp(x, -1.1, 1.1), clamp(y, -1.1, 1.1)],
        target: [cls],
        label: `Spiral ${cls} (${x.toFixed(2)}, ${y.toFixed(2)})`,
      });
    }
  }
  return rng.shuffle(samples);
}

export function getToy2DDataset(id: Toy2DDatasetId): Toy2DDataset {
  switch (id) {
    case 'moons':
      return {
        id: 'moons',
        name: 'Two Moons',
        description: 'Two interlocking crescents requiring a curved nonlinear boundary.',
        samples: generateMoonsDataset(),
      };
    case 'spiral':
      return {
        id: 'spiral',
        name: 'Two Spirals',
        description: 'A classic stress test for hidden depth and representation capacity.',
        samples: generateSpiralDataset(),
      };
    case 'xor':
    default:
      return {
        id: 'xor',
        name: 'XOR Quadrants',
        description: 'Not linearly separable — impossible for a single layer, solved by 1+ hidden layer.',
        samples: generateXorDataset(),
      };
  }
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}
