import type { SequenceSample } from '../engine/rnn/rnnCell';

export interface CharCorpusDataset {
  id: string;
  name: string;
  text: string;
  vocab: string[];
  charToIdx: Record<string, number>;
  seqLen: number;
  samples: SequenceSample[];
  sampleStrings: Array<{ prompt: string; target: string }>;
}

export const NURSERY_RHYME_CORPUS = {
  twinkle: {
    name: 'Twinkle Little Star',
    text: 'twinkle twinkle little star ',
  },
  rowboat: {
    name: 'Row Your Boat',
    text: 'row row row your boat ',
  },
  mary: {
    name: 'Mary Had a Lamb',
    text: 'mary had a little lamb ',
  },
} as const;

export type CorpusId = keyof typeof NURSERY_RHYME_CORPUS;

export function oneHotChar(ch: string, charToIdx: Record<string, number>, vocabSize: number): number[] {
  const vec = new Array<number>(vocabSize).fill(0);
  const idx = charToIdx[ch];
  if (idx !== undefined) vec[idx] = 1;
  return vec;
}

export function formatCharLabel(ch: string): string {
  if (ch === ' ') return '␣';
  if (ch === '\n') return '↵';
  return ch;
}

export function buildCharCorpusDataset(
  corpusId: CorpusId = 'twinkle',
  seqLen = 6,
): CharCorpusDataset {
  const entry = NURSERY_RHYME_CORPUS[corpusId];
  const text = entry.text;
  const vocab = Array.from(new Set(text.split(''))).sort();
  const charToIdx: Record<string, number> = {};
  vocab.forEach((c, i) => {
    charToIdx[c] = i;
  });

  const samples: SequenceSample[] = [];
  const sampleStrings: Array<{ prompt: string; target: string }> = [];

  for (let i = 0; i < text.length; i++) {
    const promptChars: string[] = [];
    for (let t = 0; t < seqLen; t++) {
      promptChars.push(text[(i + t) % text.length]);
    }
    const targetChar = text[(i + seqLen) % text.length];
    const prompt = promptChars.join('');

    samples.push({
      input: promptChars.map((c) => oneHotChar(c, charToIdx, vocab.length)),
      target: [oneHotChar(targetChar, charToIdx, vocab.length)],
      label: `"${prompt.replace(/ /g, '␣')}" → "${formatCharLabel(targetChar)}"`,
    });
    sampleStrings.push({ prompt, target: targetChar });
  }

  return {
    id: corpusId,
    name: entry.name,
    text,
    vocab,
    charToIdx,
    seqLen,
    samples,
    sampleStrings,
  };
}
