# Neural Network Playground

[![Open Live Demo](https://img.shields.io/badge/Open_Live_Demo-GitHub_Pages-0ea5e9?style=for-the-badge)](https://adityaraut1924-create.github.io/nn-playground/)
[![Tests](https://img.shields.io/badge/Gradient_Checks-Vitest-10b981?style=for-the-badge)](./src/engine/gradientCheck.test.ts)

An interactive, **100% client-side, offline-first** educational web app that teaches students and professors how neural networks actually compute and learn — animating every weighted sum, activation, gradient, BPTT norm, and LSTM gate valve directly from explicit TypeScript math.

> **Zero TensorFlow.js. Zero backend. Zero runtime network calls.**

## Highlights

- **Pure TypeScript engine (`src/engine/`)**: `Float32Array`-backed matrices, explicit forward passes (async generators yielding `StepTrace` per layer/timestep), and manually-derived backpropagation verified against numerical central-difference gradients in Vitest.
- **Three nested time scales**:
  1. **Neuron / Step mode** — step through a single sample layer-by-layer with synchronized plain-language narration and KaTeX formulas.
  2. **Pass mode** — animated light pulses travel left-to-right (forward), right-to-left (backprop), followed by a green weight-update flash.
  3. **Epoch mode** — train briskly while loss, accuracy, weight heatmaps, and 2D decision boundaries update live. Hit **Replay** anytime to drop back into Pass mode on the last epoch's traced sample.
- **Four interactive views**:
  - **ANN / MLP Playground** — XOR, Two Moons, Two Spirals, plus a bundled **MNIST Digit (0–9)** draw-a-digit canvas using a `784 → 128 → 64 → 32 → 10` network.
  - **RNN Playground** — unrolled horizontally through time on Sine Wave Next-Step and Long-Gap Echo Recall, featuring **gradient-magnitude bars** that visibly shrink backwards during BPTT.
  - **LSTM Playground** — character-level next-token prediction on public-domain nursery rhymes with **4 animated gate valves** (`f`, `i`, `c̃`, `o`), a **horizontal cell-state conveyor belt**, and an optional loss overlay against the last RNN run.
  - **Compare Page** — runs ANN vs RNN vs LSTM side by side on the same sequence-recall task with synchronized loss curves and gradient survival ratios.

## Keyboard Shortcuts

- `Space` — Play / Pause simulation
- `ArrowRight` — Advance one step / epoch

## Extending the Playground (Module Registry)

Adding a future **CNN** or **Transformer** room requires zero changes to the shell:

1. Create `src/modules/<your-room>/index.ts` exporting a `ModuleDescriptor`.
2. Register it in `src/modules/index.ts` with `registerModule(...)`.

## Tech Stack

- React 18 + TypeScript + Vite
- Tailwind CSS
- Zustand
- React Router (HashRouter for GitHub Pages)
- KaTeX (bundled fonts, 100% offline)
- Hand-written HTML5 Canvas renderers (`requestAnimationFrame`)
- Chart.js for loss/accuracy charts
- Vitest for unit & gradient-checking tests

## Local Development

```bash
npm install
npm test        # runs gradient-check tests for MLP, RNN, and LSTM
npm run dev     # starts Vite dev server
npm run build   # type-checks and builds static dist/ bundle
```

## GitHub Pages Deployment

`.github/workflows/deploy.yml` runs `npm test` and `npm run build` on every push to `main`, then publishes `dist/` to GitHub Pages. `vite.config.ts` sets `base: '/nn-playground/'` so asset paths resolve cleanly on project sites. Update the badge URL above with your GitHub username after enabling Pages in repository settings.
