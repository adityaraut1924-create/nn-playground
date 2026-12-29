import type { SequenceSample } from '../engine/rnn/rnnCell';

export type SequenceTaskId = 'sine' | 'copy';

export interface SequenceDataset {
  id: SequenceTaskId;
  name: string;
  description: string;
  taskMode: 'many_to_one' | 'many_to_many';
  inputSize: number;
  outputSize: number;
  seqLen: number;
  samples: SequenceSample[];
  /** Raw full waveform for plotting ground truth vs prediction */
  waveform?: number[];
}

export function generateSineWaveDataset(
  seqLen = 8,
  numSamples = 64,
  step = 0.28,
): SequenceDataset {
  const totalLen = numSamples + seqLen + 1;
  const waveform: number[] = [];
  for (let i = 0; i < totalLen; i++) {
    waveform.push(Math.sin(i * step));
  }

  const samples: SequenceSample[] = [];
  for (let i = 0; i < numSamples; i++) {
    const input: number[][] = [];
    for (let t = 0; t < seqLen; t++) {
      input.push([waveform[i + t]]);
    }
    const nextVal = waveform[i + seqLen];
    samples.push({
      input,
      target: [[nextVal]],
      label: `sin window [${i}..${i + seqLen - 1}] → ${nextVal.toFixed(2)}`,
    });
  }

  return {
    id: 'sine',
    name: 'Sine Wave Next-Step',
    description: 'Predict the next point of a smooth sine wave from the previous T values.',
    taskMode: 'many_to_one',
    inputSize: 1,
    outputSize: 1,
    seqLen,
    samples,
    waveform: waveform.slice(0, Math.min(48, waveform.length)),
  };
}

/**
 * Delayed sequence-copy / echo task:
 * Input encodes a binary pulse (+1 or -1) at t=0 followed by neutral zeros;
 * target at final step t=T-1 must recall the very first bit.
 * Designed specifically to reveal vanilla RNN vanishing gradients vs LSTM memory!
 */
export function generateEchoCopyDataset(seqLen = 8, numSamples = 48): SequenceDataset {
  const samples: SequenceSample[] = [];
  for (let i = 0; i < numSamples; i++) {
    const bit = i % 2 === 0 ? 1 : -1;
    const input: number[][] = [];
    for (let t = 0; t < seqLen; t++) {
      if (t === 0) {
        input.push([bit]);
      } else {
        // tiny alternating distractor noise so hidden state gets exercised
        input.push([0.12 * Math.sin((i + 1) * t)]);
      }
    }
    samples.push({
      input,
      target: [[bit]],
      label: `remember t=0 (${bit > 0 ? '+1' : '-1'}) across ${seqLen} steps`,
    });
  }

  return {
    id: 'copy',
    name: 'Long-Gap Echo Recall',
    description: 'Remember a bit from t=0 across T steps — exposes vanilla RNN vanishing gradients.',
    taskMode: 'many_to_one',
    inputSize: 1,
    outputSize: 1,
    seqLen,
    samples,
  };
}

export function getSequenceDataset(id: SequenceTaskId, seqLen = 8): SequenceDataset {
  return id === 'copy' ? generateEchoCopyDataset(seqLen) : generateSineWaveDataset(seqLen);
}
