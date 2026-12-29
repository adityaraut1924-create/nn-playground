import mnistData from './mnistSubset.json';
import type { MLPSample } from '../engine/mlp/mlpNetwork';

export interface MnistItem {
  label: number;
  pixels: number[]; // length 784, values in [0, 1]
}

function decodeHex4Bit(hex: string): number[] {
  const out = new Array<number>(hex.length);
  for (let i = 0; i < hex.length; i++) {
    out[i] = parseInt(hex[i], 16) / 15;
  }
  return out;
}

let cachedItems: MnistItem[] | null = null;

export function getMnistItems(): MnistItem[] {
  if (!cachedItems) {
    cachedItems = mnistData.samples.map((s) => ({
      label: s.label,
      pixels: decodeHex4Bit(s.hex),
    }));
  }
  return cachedItems;
}

export function getMnistMLPSamples(): MLPSample[] {
  return getMnistItems().map((item) => {
    const target = new Array<number>(10).fill(0);
    target[item.label] = 1;
    return {
      input: item.pixels,
      target,
      label: `Digit ${item.label}`,
    };
  });
}

/**
 * Downsample an HTML canvas into a centered 28x28 grayscale vector [0..1]
 * matching the bundled digit templates.
 */
export function canvasTo28x28(canvas: HTMLCanvasElement): number[] {
  const temp = document.createElement('canvas');
  temp.width = 28;
  temp.height = 28;
  const ctx = temp.getContext('2d');
  if (!ctx) return new Array<number>(784).fill(0);

  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, 28, 28);
  ctx.drawImage(canvas, 0, 0, 28, 28);

  const img = ctx.getImageData(0, 0, 28, 28).data;
  const pixels = new Array<number>(784);
  for (let i = 0; i < 784; i++) {
    pixels[i] = img[i * 4] / 255;
  }

  // Center by bounding box / center of mass if user drew something
  let minX = 28;
  let maxX = -1;
  let minY = 28;
  let maxY = -1;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      if (pixels[y * 28 + x] > 0.15) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) return pixels;

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const side = Math.max(bw, bh);
  const scale = 20 / Math.max(1, side);

  const centered = document.createElement('canvas');
  centered.width = 28;
  centered.height = 28;
  const cctx = centered.getContext('2d');
  if (!cctx) return pixels;

  cctx.fillStyle = '#000000';
  cctx.fillRect(0, 0, 28, 28);
  const dstW = bw * scale;
  const dstH = bh * scale;
  const dstX = (28 - dstW) / 2;
  const dstY = (28 - dstH) / 2;
  cctx.drawImage(temp, minX, minY, bw, bh, dstX, dstY, dstW, dstH);

  const cImg = cctx.getImageData(0, 0, 28, 28).data;
  const out = new Array<number>(784);
  for (let i = 0; i < 784; i++) {
    out[i] = cImg[i * 4] / 255;
  }
  return out;
}
