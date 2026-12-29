import { RNNCell } from '../../engine/rnn/rnnCell';
import type { ModuleDescriptor } from '../registry';
import { RnnControlPanel, type RnnConfig } from './RnnControlPanel';

export const rnnModule: ModuleDescriptor<RnnConfig> = {
  id: 'rnn',
  title: 'RNN Playground',
  shortTitle: 'RNN',
  subtitle: 'Unrolled sequence memory and Backpropagation Through Time (BPTT).',
  badge: 'Sequence',
  accent: 'orange',
  visualizerKind: 'sequence-rnn',
  whatYoullSee:
    'The same cell is unrolled across time steps t=0…T-1. Watch the orange gradient-magnitude bar shrink leftwards during backprop — the vanishing gradient problem in action.',
  concept: {
    title: 'Recurrent Neural Network (RNN)',
    summary:
      'An RNN reads a sequence one step at a time, reusing the exact same weights while carrying a hidden state vector h_t forward as its working memory.',
    bullets: [
      'Every timestep blends the new input x_t with the previous hidden state h_{t-1}.',
      'Backprop Through Time (BPTT) multiplies gradients by W_hh at every step backward.',
      'If those repeated multipliers are smaller than 1, early steps receive nearly zero gradient (vanishing gradients).',
    ],
    formula: 'h_t = \\tanh(W_{xh} x_t + W_{hh} h_{t-1} + b_h), \\quad \\frac{\\partial h_T}{\\partial h_0} = \\prod_{t=1}^{T} W_{hh}^\\top \\operatorname{diag}(\\tanh\'(z_t))',
  },
  defaultConfig: {
    hiddenSize: 6,
    seqLen: 8,
    activation: 'tanh',
    recurrentInitScale: 0.55,
    learningRate: 0.03,
    batchSize: 12,
  },
  datasets: [
    {
      id: 'sine',
      label: 'Sine Wave Next-Step',
      description: 'Predict the next continuous value of a sine wave.',
    },
    {
      id: 'copy',
      label: 'Long-Gap Echo Recall',
      description: 'Recall a bit injected at t=0 after T noisy steps.',
    },
  ],
  narrationSteps: [
    'Step t=0 initializes hidden state h_0 from input x_0.',
    'Each subsequent step updates h_t using shared recurrent weights W_hh.',
    'Loss compares final prediction ŷ with the true target.',
    'BPTT pushes gradients backwards — watch ||∂L/∂h_t|| shrink leftwards.',
  ],
  engineFactory: (config) =>
    new RNNCell({
      inputSize: 1,
      hiddenSize: config.hiddenSize,
      outputSize: 1,
      activation: config.activation,
      outputActivation: 'linear',
      loss: 'mse',
      taskMode: 'many_to_one',
      optimizer: 'adam',
      recurrentInitScale: config.recurrentInitScale,
      seed: 101,
    }),
  ControlPanel: RnnControlPanel,
};

export type { RnnConfig };
