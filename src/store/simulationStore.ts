import { create } from 'zustand';
import type { SampleTrace, StepTrace, TimeScaleMode } from '../engine/types';

export interface LogEntry {
  id: number;
  epoch: number;
  message: string;
  phase?: 'epoch' | 'forward' | 'backward' | 'update' | 'info';
}

interface SimulationState {
  // Global UI state
  isDark: boolean;
  toggleTheme: () => void;

  // Shared simulation playback state
  isPlaying: boolean;
  timeScale: TimeScaleMode;
  speed: number; // 1..10
  epoch: number;
  lossHistory: number[];
  accuracyHistory: number[];
  sampleTrace: SampleTrace | null;
  activeStepIndex: number;
  logs: LogEntry[];

  // Shared RNN vs LSTM overlay reference (lets LSTM show RNN's loss curve side by side)
  rnnReferenceLoss: number[];

  // Actions
  setPlaying: (playing: boolean) => void;
  setTimeScale: (mode: TimeScaleMode) => void;
  setSpeed: (speed: number) => void;
  recordEpoch: (epoch: number, loss: number, accuracy: number, sampleTrace: SampleTrace) => void;
  setSampleTrace: (trace: SampleTrace | null, resetStep?: boolean) => void;
  setActiveStepIndex: (index: number) => void;
  advanceStep: () => boolean; // returns true if wrapped/completed
  addLog: (epoch: number, message: string, phase?: LogEntry['phase']) => void;
  setRnnReferenceLoss: (history: number[]) => void;
  resetSimulation: (initialMessage?: string) => void;
}

let logSeq = 1;

export const useSimulationStore = create<SimulationState>((set, get) => ({
  isDark: true,
  toggleTheme: () =>
    set((s) => {
      const next = !s.isDark;
      if (typeof document !== 'undefined') {
        document.documentElement.classList.toggle('dark', next);
      }
      return { isDark: next };
    }),

  isPlaying: false,
  timeScale: 'epoch',
  speed: 4,
  epoch: 0,
  lossHistory: [],
  accuracyHistory: [],
  sampleTrace: null,
  activeStepIndex: 0,
  logs: [
    {
      id: 0,
      epoch: 0,
      message: 'Ready. Press Play (Space) to train or Step (→) to trace one layer at a time.',
      phase: 'info',
    },
  ],
  rnnReferenceLoss: [],

  setPlaying: (isPlaying) => set({ isPlaying }),
  setTimeScale: (timeScale) => set({ timeScale }),
  setSpeed: (speed) => set({ speed }),

  recordEpoch: (epoch, loss, accuracy, sampleTrace) =>
    set((s) => {
      const prevLoss = s.lossHistory[s.lossHistory.length - 1];
      const msg =
        prevLoss !== undefined
          ? `Epoch ${epoch}: loss ${prevLoss.toFixed(3)} → ${loss.toFixed(3)} · acc ${(accuracy * 100).toFixed(1)}%`
          : `Epoch ${epoch}: loss ${loss.toFixed(3)} · acc ${(accuracy * 100).toFixed(1)}%`;

      const nextLogs = [
        { id: logSeq++, epoch, message: msg, phase: 'epoch' as const },
        ...s.logs,
      ].slice(0, 40);

      return {
        epoch,
        lossHistory: [...s.lossHistory, loss].slice(-250),
        accuracyHistory: [...s.accuracyHistory, accuracy].slice(-250),
        sampleTrace,
        logs: nextLogs,
      };
    }),

  setSampleTrace: (sampleTrace, resetStep = true) =>
    set((s) => ({
      sampleTrace,
      activeStepIndex: resetStep ? 0 : s.activeStepIndex,
    })),

  setActiveStepIndex: (activeStepIndex) => set({ activeStepIndex }),

  advanceStep: () => {
    const s = get();
    const total = s.sampleTrace?.steps.length ?? 0;
    if (total === 0) return false;
    const next = s.activeStepIndex + 1;
    if (next >= total) {
      set({ activeStepIndex: 0 });
      return true;
    }
    set({ activeStepIndex: next });
    return false;
  },

  addLog: (epoch, message, phase = 'info') =>
    set((s) => ({
      logs: [{ id: logSeq++, epoch, message, phase }, ...s.logs].slice(0, 40),
    })),

  setRnnReferenceLoss: (rnnReferenceLoss) => set({ rnnReferenceLoss }),

  resetSimulation: (initialMessage) =>
    set({
      isPlaying: false,
      epoch: 0,
      lossHistory: [],
      accuracyHistory: [],
      sampleTrace: null,
      activeStepIndex: 0,
      logs: [
        {
          id: logSeq++,
          epoch: 0,
          message:
            initialMessage ??
            'Network reset with fresh weights. Press Play or Step to inspect.',
          phase: 'info',
        },
      ],
    }),
}));

export function getActiveStep(
  sampleTrace: SampleTrace | null,
  activeStepIndex: number,
): StepTrace | null {
  if (!sampleTrace || sampleTrace.steps.length === 0) return null;
  const idx = Math.max(0, Math.min(activeStepIndex, sampleTrace.steps.length - 1));
  return sampleTrace.steps[idx];
}
