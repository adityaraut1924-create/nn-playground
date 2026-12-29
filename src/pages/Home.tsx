import React from 'react';
import { Link } from 'react-router-dom';
import { MathTex } from '../components/MathTex';
import { getAllModules } from '../modules';

const ACCENT_STYLES: Record<string, { border: string; badge: string; btn: string }> = {
  sky: {
    border: 'hover:border-sky-400 dark:hover:border-sky-500',
    badge: 'bg-sky-100 text-sky-800 dark:bg-sky-950/70 dark:text-sky-300',
    btn: 'bg-sky-600 hover:bg-sky-500',
  },
  orange: {
    border: 'hover:border-orange-400 dark:hover:border-orange-500',
    badge: 'bg-orange-100 text-orange-800 dark:bg-orange-950/70 dark:text-orange-300',
    btn: 'bg-orange-600 hover:bg-orange-500',
  },
  emerald: {
    border: 'hover:border-emerald-400 dark:hover:border-emerald-500',
    badge: 'bg-emerald-100 text-emerald-800 dark:bg-emerald-950/70 dark:text-emerald-300',
    btn: 'bg-emerald-600 hover:bg-emerald-500',
  },
  purple: {
    border: 'hover:border-purple-400 dark:hover:border-purple-500',
    badge: 'bg-purple-100 text-purple-800 dark:bg-purple-950/70 dark:text-purple-300',
    btn: 'bg-purple-600 hover:bg-purple-500',
  },
};

export const Home: React.FC = () => {
  const modules = getAllModules();

  return (
    <div className="max-w-6xl mx-auto px-4 sm:px-6 py-10 space-y-12">
      {/* Hero section */}
      <section className="text-center space-y-5 max-w-3xl mx-auto">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-slate-200/70 dark:bg-slate-800 text-xs font-semibold text-slate-700 dark:text-slate-300">
          <span className="w-2 h-2 rounded-full bg-emerald-500" />
          100% Client-Side · Pure TypeScript Engine · Zero TensorFlow.js
        </div>

        <h1 className="text-4xl sm:text-5xl font-extrabold tracking-tight text-slate-900 dark:text-white leading-tight">
          See Every Number That Makes a Neural Network{' '}
          <span className="text-transparent bg-clip-text bg-gradient-to-r from-sky-500 via-cyan-400 to-emerald-400">
            Learn
          </span>
        </h1>

        <p className="text-base sm:text-lg text-slate-600 dark:text-slate-300 leading-relaxed">
          An interactive classroom lab that animates forward activations, hand-derived gradients,
          vanishing BPTT bars, and LSTM gate valves directly from explicit{' '}
          <code className="px-1.5 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800 text-sm font-mono">
            Float32Array
          </code>{' '}
          math.
        </p>

        <div className="inline-block px-4 py-2 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-sm text-sm text-slate-800 dark:text-slate-100">
          <MathTex tex="z = Wx + b \;\longrightarrow\; a = \phi(z) \;\longrightarrow\; \frac{\partial \mathcal{L}}{\partial W} = \delta x^\top" />
        </div>

        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
          <Link
            to="/module/ann"
            className="px-6 py-3 rounded-xl font-semibold text-white bg-sky-600 hover:bg-sky-500 transition-colors shadow-sm"
          >
            Launch ANN Playground →
          </Link>
          <Link
            to="/compare"
            className="px-6 py-3 rounded-xl font-semibold bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-100 border border-slate-300 dark:border-slate-700 hover:border-sky-400 transition-colors"
          >
            Compare ANN vs RNN vs LSTM
          </Link>
        </div>
      </section>

      {/* Module cards */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-bold text-slate-900 dark:text-white">
            Interactive Lab Rooms
          </h2>
          <span className="text-xs font-mono text-slate-500 dark:text-slate-400">
            Extensible via module registry
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {modules.map((mod) => {
            const style = ACCENT_STYLES[mod.accent] ?? ACCENT_STYLES.sky;
            return (
              <div
                key={mod.id}
                className={`flex flex-col justify-between p-5 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 transition-all shadow-panel dark:shadow-panel-dark ${style.border}`}
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span
                      className={`px-2.5 py-0.5 rounded-full text-[11px] font-bold uppercase tracking-wide ${style.badge}`}
                    >
                      {mod.badge}
                    </span>
                    <span className="text-xs font-mono text-slate-400">{mod.datasets.length} tasks</span>
                  </div>
                  <h3 className="text-xl font-bold text-slate-900 dark:text-white">{mod.title}</h3>
                  <p className="text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
                    {mod.subtitle}
                  </p>
                  <div className="px-3 py-2 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200/80 dark:border-slate-800 text-xs overflow-x-auto">
                    <MathTex tex={mod.concept.formula} />
                  </div>
                </div>

                <Link
                  to={`/module/${mod.id}`}
                  className={`mt-5 inline-flex items-center justify-center px-4 py-2.5 rounded-xl text-sm font-semibold text-white transition-colors ${style.btn}`}
                >
                  Open {mod.shortTitle} Room →
                </Link>
              </div>
            );
          })}
        </div>
      </section>

      {/* Three nested time scales */}
      <section className="p-6 rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
        <h2 className="text-lg font-bold text-slate-900 dark:text-white">
          Three Nested Time Scales
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-sm">
          <div className="p-4 rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200/70 dark:border-slate-800">
            <div className="font-bold text-sky-600 dark:text-sky-400 mb-1">1. Neuron / Step Mode</div>
            <p className="text-slate-600 dark:text-slate-300 text-xs leading-relaxed">
              Pause on a single sample and step through one layer or neuron at a time with live narration and KaTeX formulas in lockstep.
            </p>
          </div>
          <div className="p-4 rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200/70 dark:border-slate-800">
            <div className="font-bold text-orange-600 dark:text-orange-400 mb-1">2. Pass Mode</div>
            <p className="text-slate-600 dark:text-slate-300 text-xs leading-relaxed">
              Watch sky-blue pulses flow left-to-right, orange gradient pulses travel right-to-left, and a green flash update the weights.
            </p>
          </div>
          <div className="p-4 rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200/70 dark:border-slate-800">
            <div className="font-bold text-emerald-600 dark:text-emerald-400 mb-1">3. Epoch Mode</div>
            <p className="text-slate-600 dark:text-slate-300 text-xs leading-relaxed">
              Train briskly while loss, accuracy, and the 2D decision boundary reshape live. Hit Replay anytime to slow-mo the last sample.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
};
