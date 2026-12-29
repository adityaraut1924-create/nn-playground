import React, { useState } from 'react';
import { MathTex } from './MathTex';

interface ConceptAccordionProps {
  title: string;
  summary: string;
  bullets: string[];
  formula?: string;
}

export const ConceptAccordion: React.FC<ConceptAccordionProps> = ({
  title,
  summary,
  bullets,
  formula,
}) => {
  const [open, setOpen] = useState(false);

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="w-full px-4 py-2.5 flex items-center justify-between text-left hover:bg-slate-50 dark:hover:bg-slate-800/60 transition-colors"
      >
        <div className="flex items-center gap-2.5">
          <span className="inline-flex items-center justify-center w-6 h-6 rounded-full bg-sky-100 dark:bg-sky-900/50 text-sky-700 dark:text-sky-300 text-xs font-bold">
            ?
          </span>
          <span className="text-sm font-semibold text-slate-800 dark:text-slate-100">
            {title} — 60-Second Concept Guide
          </span>
        </div>
        <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
          {open ? 'Hide ▲' : 'Read ▼'}
        </span>
      </button>

      {open && (
        <div className="px-4 pb-4 pt-2 border-t border-slate-100 dark:border-slate-800 text-sm text-slate-600 dark:text-slate-300 space-y-2.5">
          <p>{summary}</p>
          <ul className="list-disc pl-5 space-y-1 text-xs sm:text-sm">
            {bullets.map((b, i) => (
              <li key={i}>{b}</li>
            ))}
          </ul>
          {formula && (
            <div className="px-3 py-2 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 overflow-x-auto text-slate-900 dark:text-slate-100">
              <MathTex tex={formula} />
            </div>
          )}
        </div>
      )}
    </div>
  );
};
