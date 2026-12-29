import { describe, expect, it } from 'vitest';
import {
  LSTMCell,
  MLPNetwork,
  RNNCell,
  computeLoss,
  type SequenceSample,
} from './index';

function relError(analytic: number, numeric: number): number {
  const denom = Math.max(1e-4, Math.abs(analytic) + Math.abs(numeric));
  return Math.abs(analytic - numeric) / denom;
}

/**
 * Finite-difference central gradient check tailored for Float32Array parameters.
 * Optimal central-diff step for float32 is ~ cbrt(1.19e-7) ≈ 4.9e-3.
 */
function checkParamArray(
  label: string,
  param: Float32Array,
  analyticGrad: Float32Array,
  computeLossFn: () => number,
  eps = 5e-3,
  maxTol = 2.5e-2,
  absTol = 2e-3,
): { maxRel: number; worstIdx: number } {
  let maxRel = 0;
  let worstIdx = -1;
  for (let i = 0; i < param.length; i++) {
    const orig = param[i];
    param[i] = orig + eps;
    const lossPlus = computeLossFn();
    param[i] = orig - eps;
    const lossMinus = computeLossFn();
    param[i] = orig;

    const numeric = (lossPlus - lossMinus) / (2 * eps);
    const analytic = analyticGrad[i];
    const diff = Math.abs(analytic - numeric);
    const rel = relError(analytic, numeric);

    if (diff > absTol && rel > maxRel) {
      maxRel = rel;
      worstIdx = i;
    }
  }
  expect(
    maxRel,
    `${label} failed gradient check (worst idx=${worstIdx}, maxRel=${maxRel.toExponential(3)})`,
  ).toBeLessThan(maxTol);
  return { maxRel, worstIdx };
}

describe('Gradient checks — MLP (DenseLayer)', () => {
  it('matches numerical gradients for tanh + bce', () => {
    const net = new MLPNetwork({
      layerSizes: [3, 4, 3, 1],
      hiddenActivation: 'tanh',
      outputActivation: 'sigmoid',
      loss: 'bce',
      seed: 7,
    });
    const x = [0.6, -0.4, 0.25];
    const y = [1.0];

    net.zeroGrad();
    net.forward(x);
    net.backward(y, true);

    const lossFn = () => {
      const p = net.forward(x);
      return computeLoss('bce', p, y);
    };

    for (let l = 0; l < net.layers.length; l++) {
      const layer = net.layers[l];
      const gradW = new Float32Array(layer.gradW.data);
      const gradB = new Float32Array(layer.gradB);
      checkParamArray(`MLP(tanh+bce) layer ${l} W`, layer.weights.data, gradW, lossFn);
      checkParamArray(`MLP(tanh+bce) layer ${l} b`, layer.biases, gradB, lossFn);
    }
  });

  it('matches numerical gradients for sigmoid + mse', () => {
    const net = new MLPNetwork({
      layerSizes: [2, 3, 2],
      hiddenActivation: 'sigmoid',
      outputActivation: 'sigmoid',
      loss: 'mse',
      seed: 13,
    });
    const x = [-0.8, 0.7];
    const y = [0.2, 0.9];

    net.zeroGrad();
    net.forward(x);
    net.backward(y, true);

    const lossFn = () => {
      const p = net.forward(x);
      return computeLoss('mse', p, y);
    };

    for (let l = 0; l < net.layers.length; l++) {
      const layer = net.layers[l];
      const gradW = new Float32Array(layer.gradW.data);
      const gradB = new Float32Array(layer.gradB);
      checkParamArray(`MLP(sigmoid+mse) layer ${l} W`, layer.weights.data, gradW, lossFn);
      checkParamArray(`MLP(sigmoid+mse) layer ${l} b`, layer.biases, gradB, lossFn);
    }
  });

  it('matches numerical gradients for relu + softmax + cross_entropy', () => {
    const net = new MLPNetwork({
      layerSizes: [3, 4, 3],
      hiddenActivation: 'relu',
      outputActivation: 'softmax',
      loss: 'cross_entropy',
      seed: 29,
    });
    const x = [0.7, 0.5, -0.3];
    const y = [0, 1, 0];

    // Push biases slightly positive so hidden ReLU units stay strictly away from the kink at 0
    for (let l = 0; l < net.layers.length - 1; l++) {
      for (let i = 0; i < net.layers[l].biases.length; i++) {
        net.layers[l].biases[i] = 0.5;
      }
    }

    net.zeroGrad();
    net.forward(x);
    net.backward(y, true);

    const lossFn = () => {
      const p = net.forward(x);
      return computeLoss('cross_entropy', p, y);
    };

    for (let l = 0; l < net.layers.length; l++) {
      const layer = net.layers[l];
      const gradW = new Float32Array(layer.gradW.data);
      const gradB = new Float32Array(layer.gradB);
      checkParamArray(`MLP(relu+ce) layer ${l} W`, layer.weights.data, gradW, lossFn);
      checkParamArray(`MLP(relu+ce) layer ${l} b`, layer.biases, gradB, lossFn);
    }
  });

  it('trains XOR to high accuracy with visibly decreasing loss', () => {
    const net = new MLPNetwork({
      layerSizes: [2, 6, 6, 1],
      hiddenActivation: 'tanh',
      outputActivation: 'sigmoid',
      loss: 'bce',
      optimizer: 'adam',
      seed: 42,
    });
    const xor = [
      { input: [-1, -1], target: [0] },
      { input: [-1, 1], target: [1] },
      { input: [1, -1], target: [1] },
      { input: [1, 1], target: [0] },
    ];
    const first = net.trainEpoch(xor, 4, 0.08);
    let last = first;
    for (let e = 0; e < 120; e++) {
      last = net.trainEpoch(xor, 4, 0.08);
    }
    expect(last.avgLoss).toBeLessThan(first.avgLoss * 0.25);
    expect(last.accuracy).toBe(1);
  });
});

describe('Gradient checks — RNNCell (BPTT)', () => {
  it('matches numerical gradients for many-to-one tanh + mse', () => {
    const rnn = new RNNCell({
      inputSize: 2,
      hiddenSize: 3,
      outputSize: 1,
      activation: 'tanh',
      outputActivation: 'linear',
      loss: 'mse',
      taskMode: 'many_to_one',
      clipGradNorm: 0,
      seed: 19,
    });
    const seq = [
      [0.2, -0.5],
      [0.7, 0.1],
      [-0.4, 0.8],
      [0.3, -0.2],
    ];
    const targets = [[0.5]];

    rnn.zeroGrad();
    rnn.forward(seq);
    rnn.backward(targets, true);

    const gWxh = new Float32Array(rnn.gradWxh.data);
    const gWhh = new Float32Array(rnn.gradWhh.data);
    const gBh = new Float32Array(rnn.gradBh);
    const gWhy = new Float32Array(rnn.gradWhy.data);
    const gBy = new Float32Array(rnn.gradBy);

    const lossFn = () => {
      const outs = rnn.forward(seq);
      return computeLoss('mse', outs[outs.length - 1], targets[0]);
    };

    checkParamArray('RNN(m2o) Wxh', rnn.Wxh.data, gWxh, lossFn);
    checkParamArray('RNN(m2o) Whh', rnn.Whh.data, gWhh, lossFn);
    checkParamArray('RNN(m2o) bh', rnn.bh, gBh, lossFn);
    checkParamArray('RNN(m2o) Why', rnn.Why.data, gWhy, lossFn);
    checkParamArray('RNN(m2o) by', rnn.by, gBy, lossFn);
  });

  it('matches numerical gradients for many-to-many softmax + cross_entropy', () => {
    const rnn = new RNNCell({
      inputSize: 3,
      hiddenSize: 3,
      outputSize: 3,
      activation: 'tanh',
      outputActivation: 'softmax',
      loss: 'cross_entropy',
      taskMode: 'many_to_many',
      clipGradNorm: 0,
      seed: 31,
    });
    const seq = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
    const targets = [
      [0, 1, 0],
      [0, 0, 1],
      [1, 0, 0],
    ];

    rnn.zeroGrad();
    rnn.forward(seq);
    rnn.backward(targets, true);

    const gWxh = new Float32Array(rnn.gradWxh.data);
    const gWhh = new Float32Array(rnn.gradWhh.data);
    const gBh = new Float32Array(rnn.gradBh);
    const gWhy = new Float32Array(rnn.gradWhy.data);
    const gBy = new Float32Array(rnn.gradBy);

    const lossFn = () => {
      const outs = rnn.forward(seq);
      let total = 0;
      for (let t = 0; t < outs.length; t++) {
        total += computeLoss('cross_entropy', outs[t], targets[t]) / outs.length;
      }
      return total;
    };

    checkParamArray('RNN(m2m) Wxh', rnn.Wxh.data, gWxh, lossFn);
    checkParamArray('RNN(m2m) Whh', rnn.Whh.data, gWhh, lossFn);
    checkParamArray('RNN(m2m) bh', rnn.bh, gBh, lossFn);
    checkParamArray('RNN(m2m) Why', rnn.Why.data, gWhy, lossFn);
    checkParamArray('RNN(m2m) by', rnn.by, gBy, lossFn);
  });

  it('exhibits shrinking gradient norms earlier in time (vanishing gradients)', () => {
    const rnn = new RNNCell({
      inputSize: 1,
      hiddenSize: 6,
      outputSize: 1,
      activation: 'tanh',
      outputActivation: 'linear',
      loss: 'mse',
      taskMode: 'many_to_one',
      recurrentInitScale: 0.45,
      seed: 101,
    });
    const seq = Array.from({ length: 10 }, (_, t) => [Math.sin(t * 0.5)]);
    const target = [[Math.sin(10 * 0.5)]];
    const trace = rnn.traceSample(seq, target, 0.02);
    const latestGrad = trace.backwardSteps[0].gradNorm ?? 0; // t = 9
    const earliestGrad = trace.backwardSteps[trace.backwardSteps.length - 1].gradNorm ?? 0; // t = 0
    expect(earliestGrad).toBeLessThan(latestGrad * 0.25);
  });
});

describe('Gradient checks — LSTMCell (BPTT through 4 gates)', () => {
  it('matches numerical gradients for many-to-one softmax + cross_entropy', () => {
    const lstm = new LSTMCell({
      inputSize: 3,
      hiddenSize: 3,
      outputSize: 3,
      outputActivation: 'softmax',
      loss: 'cross_entropy',
      taskMode: 'many_to_one',
      clipGradNorm: 0,
      seed: 55,
    });
    const seq = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
      [1, 0, 0],
    ];
    const targets = [[0, 1, 0]];

    lstm.zeroGrad();
    lstm.forward(seq);
    lstm.backward(targets, true);

    const grads = {
      Wf: new Float32Array(lstm.gradWf.data),
      bf: new Float32Array(lstm.gradBf),
      Wi: new Float32Array(lstm.gradWi.data),
      bi: new Float32Array(lstm.gradBi),
      Wg: new Float32Array(lstm.gradWg.data),
      bg: new Float32Array(lstm.gradBg),
      Wo: new Float32Array(lstm.gradWo.data),
      bo: new Float32Array(lstm.gradBo),
      Why: new Float32Array(lstm.gradWhy.data),
      by: new Float32Array(lstm.gradBy),
    };

    const lossFn = () => {
      const outs = lstm.forward(seq);
      return computeLoss('cross_entropy', outs[outs.length - 1], targets[0]);
    };

    checkParamArray('LSTM(m2o) Wf', lstm.Wf.data, grads.Wf, lossFn);
    checkParamArray('LSTM(m2o) bf', lstm.bf, grads.bf, lossFn);
    checkParamArray('LSTM(m2o) Wi', lstm.Wi.data, grads.Wi, lossFn);
    checkParamArray('LSTM(m2o) bi', lstm.bi, grads.bi, lossFn);
    checkParamArray('LSTM(m2o) Wg', lstm.Wg.data, grads.Wg, lossFn);
    checkParamArray('LSTM(m2o) bg', lstm.bg, grads.bg, lossFn);
    checkParamArray('LSTM(m2o) Wo', lstm.Wo.data, grads.Wo, lossFn);
    checkParamArray('LSTM(m2o) bo', lstm.bo, grads.bo, lossFn);
    checkParamArray('LSTM(m2o) Why', lstm.Why.data, grads.Why, lossFn);
    checkParamArray('LSTM(m2o) by', lstm.by, grads.by, lossFn);
  });

  it('matches numerical gradients for many-to-many linear + mse', () => {
    const lstm = new LSTMCell({
      inputSize: 2,
      hiddenSize: 3,
      outputSize: 1,
      outputActivation: 'linear',
      loss: 'mse',
      taskMode: 'many_to_many',
      clipGradNorm: 0,
      seed: 77,
    });
    const seq = [
      [0.1, 0.8],
      [-0.5, 0.3],
      [0.9, -0.4],
    ];
    const targets = [[0.2], [-0.1], [0.7]];

    lstm.zeroGrad();
    lstm.forward(seq);
    lstm.backward(targets, true);

    const grads = {
      Wf: new Float32Array(lstm.gradWf.data),
      bf: new Float32Array(lstm.gradBf),
      Wi: new Float32Array(lstm.gradWi.data),
      bi: new Float32Array(lstm.gradBi),
      Wg: new Float32Array(lstm.gradWg.data),
      bg: new Float32Array(lstm.gradBg),
      Wo: new Float32Array(lstm.gradWo.data),
      bo: new Float32Array(lstm.gradBo),
      Why: new Float32Array(lstm.gradWhy.data),
      by: new Float32Array(lstm.gradBy),
    };

    const lossFn = () => {
      const outs = lstm.forward(seq);
      let total = 0;
      for (let t = 0; t < outs.length; t++) {
        total += computeLoss('mse', outs[t], targets[t]) / outs.length;
      }
      return total;
    };

    checkParamArray('LSTM(m2m) Wf', lstm.Wf.data, grads.Wf, lossFn);
    checkParamArray('LSTM(m2m) bf', lstm.bf, grads.bf, lossFn);
    checkParamArray('LSTM(m2m) Wi', lstm.Wi.data, grads.Wi, lossFn);
    checkParamArray('LSTM(m2m) bi', lstm.bi, grads.bi, lossFn);
    checkParamArray('LSTM(m2m) Wg', lstm.Wg.data, grads.Wg, lossFn);
    checkParamArray('LSTM(m2m) bg', lstm.bg, grads.bg, lossFn);
    checkParamArray('LSTM(m2m) Wo', lstm.Wo.data, grads.Wo, lossFn);
    checkParamArray('LSTM(m2m) bo', lstm.bo, grads.bo, lossFn);
    checkParamArray('LSTM(m2m) Why', lstm.Why.data, grads.Why, lossFn);
    checkParamArray('LSTM(m2m) by', lstm.by, grads.by, lossFn);
  });

  it('reduces loss on a tiny character-sequence task', () => {
    const vocab = ['a', 'b', 'c', 'd'];
    const oneHot = (ch: string) => vocab.map((v) => (v === ch ? 1 : 0));
    const samples: SequenceSample[] = [
      { input: ['a', 'b', 'c'].map(oneHot), target: [oneHot('d')] },
      { input: ['b', 'c', 'd'].map(oneHot), target: [oneHot('a')] },
      { input: ['c', 'd', 'a'].map(oneHot), target: [oneHot('b')] },
      { input: ['d', 'a', 'b'].map(oneHot), target: [oneHot('c')] },
    ];
    const lstm = new LSTMCell({
      inputSize: vocab.length,
      hiddenSize: 6,
      outputSize: vocab.length,
      outputActivation: 'softmax',
      loss: 'cross_entropy',
      taskMode: 'many_to_one',
      seed: 12,
    });
    const first = lstm.trainEpoch(samples, 4, 0.08);
    let last = first;
    for (let e = 0; e < 50; e++) {
      last = lstm.trainEpoch(samples, 4, 0.08);
    }
    expect(last.avgLoss).toBeLessThan(first.avgLoss * 0.25);
    expect(last.accuracy).toBe(1);
  });
});
