import React from 'react';
import type { StepTrace } from '../engine/types';
import { MathTex } from './MathTex';

interface StepExplainerProps {
  step: StepTrace | null;
  stepIndex: number;
  totalSteps: number;
  sampleLabel?: string;
}

export const StepExplainer: React.FC<StepExplainerProps> = ({
  step,
  stepIndex,
  totalSteps,
  sampleLabel,
}) => {
  const phase = step?.phase ?? 'forward';
  const badgeClass =
    phase === 'backward'
      ? 'bg-orange-100 text-orange-800 border-orange-300 dark:bg-orange-950/60 dark:text-orange-300 dark:border-orange-800'
      : phase === 'update'
        ? 'bg-emerald-100 text-emerald-800 border-emerald-300 dark:bg-emerald-950/60 dark:text-emerald-300 dark:border-emerald-800'
        : 'bg-sky-100 text-sky-800 border-sky-300 dark:bg-sky-950/60 dark:text-sky-300 dark:border-sky-800';

  const phaseLabel =
    phase === 'backward'
      ? 'BACKPROP'
      : phase === 'update'
        ? 'WEIGHT UPDATE'
        : 'FORWARD PASS';

  return (
    <div className="px-4 py-3 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-panel dark:shadow-panel-dark flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span
            className={`px-2 py-0.5 text-[10.5px] font-bold tracking-wider uppercase rounded border ${badgeClass}`}
          >
            {phaseLabel}
          </span>
          <span className="text-xs font-semibold text-slate-700 dark:text-slate-200">
            {step?.label ?? 'Waiting for trace'}
          </span>
          {sampleLabel && (
            <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
              · {sampleLabel}
            </span>
          )}
        </div>
        {totalSteps > 0 && (
          <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
            Step {stepIndex + 1} / {totalSteps}
          </span>
        )}
      </div>

      <p className="text-sm text-slate-700 dark:text-slate-200 leading-snug">
        {step?.narration ??
          'Press Step (→) to walk one layer at a time through weighted sums, activations, and hand-derived gradients.'}
      </p>

      {step?.formula && (
        <div className="overflow-x-auto px-3 py-2 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200/80 dark:border-slate-800 text-sm text-slate-900 dark:text-slate-100">
          <MathTex tex={step.formula} />
        </div>
      )}
    </div>
  );
};
