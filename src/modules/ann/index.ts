import { MLPNetwork } from '../../engine/mlp/mlpNetwork';
import type { ModuleDescriptor } from '../registry';
import { AnnControlPanel, type AnnConfig } from './AnnControlPanel';

export function buildAnnLayerSizes(config: AnnConfig, datasetId: string): number[] {
  if (datasetId === 'mnist') {
    return [784, 128, 64, 32, 10];
  }
  const hidden = Array.from({ length: config.hiddenLayers }, () => config.neuronsPerLayer);
  return [2, ...hidden, 1];
}

export const annModule: ModuleDescriptor<AnnConfig> = {
  id: 'ann',
  title: 'ANN / MLP Playground',
  shortTitle: 'ANN / MLP',
  subtitle: 'Dense feedforward layers learning nonlinear boundaries and handwritten digits.',
  badge: 'Feedforward',
  accent: 'sky',
  visualizerKind: 'feedforward',
  whatYoullSee:
    'Watch weighted sums and activations ripple left-to-right, then exact chain-rule gradients pulse right-to-left to bend the decision boundary.',
  concept: {
    title: 'Multi-Layer Perceptron (MLP)',
    summary:
      'An MLP stacks layers of simple weighted-sum neurons separated by nonlinear activations. Stacking layers lets it curve flat lines into arbitrary decision boundaries.',
    bullets: [
      'Forward pass: each neuron computes z = w·x + b, then applies an activation like tanh or ReLU.',
      'Loss measures how far the prediction is from the true label.',
      'Backprop applies the chain rule right-to-left, assigning blame (∂L/∂W) to every single weight.',
    ],
    formula: 'a^{(l)} = \\phi\\big(W^{(l)} a^{(l-1)} + b^{(l)}\\big), \\quad W \\leftarrow W - \\eta \\frac{\\partial \\mathcal{L}}{\\partial W}',
  },
  defaultConfig: {
    hiddenLayers: 2,
    neuronsPerLayer: 5,
    activation: 'tanh',
    learningRate: 0.05,
    batchSize: 16,
  },
  datasets: [
    {
      id: 'xor',
      label: 'XOR Quadrants',
      description: 'Classic non-linearly separable 2D quadrants.',
    },
    {
      id: 'moons',
      label: 'Two Moons',
      description: 'Interlocking crescents requiring smooth curvature.',
    },
    {
      id: 'spiral',
      label: 'Two Spirals',
      description: 'Challenging multi-turn spiral boundary.',
    },
    {
      id: 'mnist',
      label: 'MNIST Digits (0–9)',
      description: 'Draw-a-digit mode using the 784-128-64-32-10 network.',
    },
  ],
  narrationSteps: [
    'Input coordinates enter the left layer.',
    'Each hidden neuron multiplies inputs by weights, adds bias, and activates.',
    'Output layer predicts class probability.',
    'Backprop pushes error gradients back to adjust every edge.',
  ],
  engineFactory: (config, datasetId) => {
    const isMnist = datasetId === 'mnist';
    return new MLPNetwork({
      layerSizes: buildAnnLayerSizes(config, datasetId),
      hiddenActivation: config.activation,
      outputActivation: isMnist ? 'softmax' : 'sigmoid',
      loss: isMnist ? 'cross_entropy' : 'bce',
      optimizer: 'adam',
      seed: 42,
    });
  },
  ControlPanel: AnnControlPanel,
};

export type { AnnConfig };
