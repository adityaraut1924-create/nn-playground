import { describe, expect, it } from 'vitest';
import { buildCharCorpusDataset } from '../datasets/charCorpus';
import { getMnistMLPSamples } from '../datasets/mnistSubset';
import { generateEchoCopyDataset, generateSineWaveDataset } from '../datasets/sineWave';
import { getToy2DDataset } from '../datasets/xorMoons';
import { LSTMCell, MLPNetwork, RNNCell } from './index';

describe('End-to-end training convergence across playground tasks', () => {
  it('ANN learns XOR quadrants with decreasing loss and high accuracy', () => {
    const ds = getToy2DDataset('xor').samples;
    const net = new MLPNetwork({
      layerSizes: [2, 5, 5, 1],
      hiddenActivation: 'tanh',
      outputActivation: 'sigmoid',
      loss: 'bce',
      optimizer: 'adam',
      seed: 42,
    });
    const first = net.trainEpoch(ds, 16, 0.05);
    let last = first;
    for (let e = 0; e < 35; e++) {
      last = net.trainEpoch(ds, 16, 0.05);
    }
    expect(last.avgLoss).toBeLessThan(first.avgLoss * 0.45);
    expect(last.accuracy).toBeGreaterThanOrEqual(0.9);
  });

  it('ANN learns Two Moons with decreasing loss and high accuracy', () => {
    const ds = getToy2DDataset('moons').samples;
    const net = new MLPNetwork({
      layerSizes: [2, 5, 5, 1],
      hiddenActivation: 'tanh',
      outputActivation: 'sigmoid',
      loss: 'bce',
      optimizer: 'adam',
      seed: 42,
    });
    const first = net.trainEpoch(ds, 16, 0.05);
    let last = first;
    for (let e = 0; e < 35; e++) {
      last = net.trainEpoch(ds, 16, 0.05);
    }
    expect(last.avgLoss).toBeLessThan(first.avgLoss * 0.4);
    expect(last.accuracy).toBeGreaterThanOrEqual(0.9);
  });

  it('ANN 784-128-64-32-10 reduces loss on bundled MNIST subset', () => {
    const ds = getMnistMLPSamples();
    const net = new MLPNetwork({
      layerSizes: [784, 128, 64, 32, 10],
      hiddenActivation: 'relu',
      outputActivation: 'softmax',
      loss: 'cross_entropy',
      optimizer: 'adam',
      seed: 42,
    });
    const first = net.trainEpoch(ds, 8, 0.01);
    let last = first;
    for (let e = 0; e < 6; e++) {
      last = net.trainEpoch(ds, 8, 0.01);
    }
    expect(last.avgLoss).toBeLessThan(first.avgLoss * 0.65);
  });

  it('RNN learns Sine Wave next-step prediction', () => {
    const ds = generateSineWaveDataset(8);
    const rnn = new RNNCell({
      inputSize: 1,
      hiddenSize: 6,
      outputSize: 1,
      activation: 'tanh',
      outputActivation: 'linear',
      loss: 'mse',
      taskMode: 'many_to_one',
      optimizer: 'adam',
      recurrentInitScale: 0.55,
      seed: 101,
    });
    const first = rnn.trainEpoch(ds.samples, 12, 0.03);
    let last = first;
    for (let e = 0; e < 25; e++) {
      last = rnn.trainEpoch(ds.samples, 12, 0.03);
    }
    expect(last.avgLoss).toBeLessThan(first.avgLoss * 0.3);
  });

  it('LSTM learns nursery-rhyme character prediction and preserves gradient highway vs RNN', () => {
    const corpus = buildCharCorpusDataset('twinkle', 6);
    const lstm = new LSTMCell({
      inputSize: corpus.vocab.length,
      hiddenSize: 8,
      outputSize: corpus.vocab.length,
      outputActivation: 'softmax',
      loss: 'cross_entropy',
      taskMode: 'many_to_one',
      optimizer: 'adam',
      forgetBias: 1.0,
      seed: 202,
    });
    const first = lstm.trainEpoch(corpus.samples, 8, 0.06);
    let last = first;
    for (let e = 0; e < 25; e++) {
      last = lstm.trainEpoch(corpus.samples, 8, 0.06);
    }
    expect(last.avgLoss).toBeLessThan(first.avgLoss * 0.4);

    // Compare gradient survival ratio across Echo Recall T=10
    const echo = generateEchoCopyDataset(10, 12);
    const rnn = new RNNCell({
      inputSize: 1,
      hiddenSize: 6,
      outputSize: 1,
      activation: 'tanh',
      outputActivation: 'tanh',
      loss: 'mse',
      taskMode: 'many_to_one',
      recurrentInitScale: 0.55,
      seed: 42,
    });
    const lstmEcho = new LSTMCell({
      inputSize: 1,
      hiddenSize: 6,
      outputSize: 1,
      outputActivation: 'tanh',
      loss: 'mse',
      taskMode: 'many_to_one',
      forgetBias: 1.0,
      seed: 42,
    });
    const rEpoch = rnn.trainEpoch(echo.samples, 6, 0.02);
    const lEpoch = lstmEcho.trainEpoch(echo.samples, 6, 0.02);
    const rNorms = rEpoch.timestepGradNorms ?? [];
    const cNorms = lEpoch.cellGradNorms ?? [];
    const rRatio = rNorms[0] / Math.max(1e-8, rNorms[rNorms.length - 1]);
    const cRatio = cNorms[0] / Math.max(1e-8, cNorms[cNorms.length - 1]);
    expect(cRatio).toBeGreaterThan(rRatio);
  });

  it('Async forwardSteps and backwardSteps yield valid StepTrace timelines', async () => {
    const net = new MLPNetwork({
      layerSizes: [2, 4, 4, 1],
      hiddenActivation: 'tanh',
      outputActivation: 'sigmoid',
      loss: 'bce',
      seed: 1,
    });
    const fwd = [];
    for await (const step of net.forwardSteps([0.5, -0.5])) {
      fwd.push(step);
    }
    const bwd = [];
    for await (const step of net.backwardSteps([1])) {
      bwd.push(step);
    }
    expect(fwd.length).toBe(4); // input + 2 hidden + output
    expect(bwd.length).toBe(3); // output + 2 hidden (right-to-left)
    expect(bwd[0].layerId).toBe('output-3');
    expect(bwd[bwd.length - 1].layerId).toBe('hidden-1');
  });
});
