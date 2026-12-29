import { buildCharCorpusDataset, type CorpusId } from '../../datasets/charCorpus';
import { LSTMCell } from '../../engine/lstm/lstmCell';
import type { ModuleDescriptor } from '../registry';
import { LstmControlPanel, type LstmConfig } from './LstmControlPanel';

export const lstmModule: ModuleDescriptor<LstmConfig> = {
  id: 'lstm',
  title: 'LSTM Playground',
  shortTitle: 'LSTM',
  subtitle: 'Gated memory valves and the cell-state conveyor belt predicting characters.',
  badge: 'Gated Memory',
  accent: 'emerald',
  visualizerKind: 'sequence-lstm',
  whatYoullSee:
    'Four learned valves (forget, input, candidate, output) open near 1.0 or close near 0.0 at every character, while the green cell-state conveyor carries gradients straight back through time.',
  concept: {
    title: 'Long Short-Term Memory (LSTM)',
    summary:
      'LSTMs fix vanilla RNN vanishing gradients by introducing a dedicated cell-state highway c_t regulated by three sigmoid gates and a candidate update.',
    bullets: [
      'Forget gate (f_t): decides how much of the old cell memory c_{t-1} to keep.',
      'Input gate (i_t) & Candidate (c̃_t): decide what new information to write onto the conveyor.',
      'Output gate (o_t): exposes part of the cell state as hidden state h_t for prediction.',
      'Additive update c_t = f_t⊙c_{t-1} + i_t⊙c̃_t lets BPTT gradients flow far back without decaying exponentially.',
    ],
    formula: 'c_t = f_t \\odot c_{t-1} + i_t \\odot \\tilde{c}_t, \\quad h_t = o_t \\odot \\tanh(c_t)',
  },
  defaultConfig: {
    hiddenSize: 8,
    seqLen: 6,
    forgetBias: 1.0,
    learningRate: 0.06,
    batchSize: 8,
  },
  datasets: [
    {
      id: 'twinkle',
      label: 'Twinkle Little Star',
      description: 'Character-level next-token prediction on a tiny public-domain rhyme.',
    },
    {
      id: 'rowboat',
      label: 'Row Your Boat',
      description: 'Repetitive phrase structure ideal for inspecting forget gates.',
    },
    {
      id: 'mary',
      label: 'Mary Had a Lamb',
      description: 'Short rhythmic character sequence.',
    },
  ],
  narrationSteps: [
    'One-hot character x_t concatenates with previous hidden state h_{t-1}.',
    'Forget, input, candidate, and output gates open or close per neuron.',
    'Cell state conveyor c_t updates additively, protecting long-range memory.',
    'Compare green ||∂L/∂c_t|| bars against orange vanilla-RNN gradients!',
  ],
  engineFactory: (config, datasetId) => {
    const ds = buildCharCorpusDataset((datasetId as CorpusId) || 'twinkle', config.seqLen);
    return new LSTMCell({
      inputSize: ds.vocab.length,
      hiddenSize: config.hiddenSize,
      outputSize: ds.vocab.length,
      outputActivation: 'softmax',
      loss: 'cross_entropy',
      taskMode: 'many_to_one',
      optimizer: 'adam',
      forgetBias: config.forgetBias,
      seed: 202,
    });
  },
  ControlPanel: LstmControlPanel,
};

export type { LstmConfig };
