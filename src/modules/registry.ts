import type React from 'react';
import type { NetworkEngine } from '../engine/types';

export interface DatasetDescriptor {
  id: string;
  label: string;
  description: string;
}

export interface ConceptGuide {
  title: string;
  summary: string;
  bullets: string[];
  formula: string;
}

export interface ControlPanelProps<TConfig> {
  config: TConfig;
  onChange: (patch: Partial<TConfig>, resetRequired?: boolean) => void;
  parameterCount: number;
  activeDatasetId: string;
  onDatasetChange: (datasetId: string) => void;
}

/**
 * Core extensibility contract:
 * Adding a new room (e.g. CNN or Transformer) requires adding one folder
 * and registering one ModuleDescriptor here.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export interface ModuleDescriptor<TConfig = any> {
  id: 'ann' | 'rnn' | 'lstm' | string;
  title: string;
  shortTitle: string;
  subtitle: string;
  badge: string;
  accent: 'sky' | 'orange' | 'emerald' | 'purple';
  whatYoullSee: string;
  concept: ConceptGuide;
  defaultConfig: TConfig;
  datasets: DatasetDescriptor[];
  narrationSteps: string[];
  engineFactory: (config: TConfig, datasetId: string) => NetworkEngine;
  ControlPanel: React.FC<ControlPanelProps<TConfig>>;
  /** Hint for which canvas renderer to use */
  visualizerKind: 'feedforward' | 'sequence-rnn' | 'sequence-lstm';
}

const registry: ModuleDescriptor[] = [];

export function registerModule<TConfig>(descriptor: ModuleDescriptor<TConfig>): void {
  const existingIdx = registry.findIndex((m) => m.id === descriptor.id);
  if (existingIdx >= 0) {
    registry[existingIdx] = descriptor;
  } else {
    registry.push(descriptor);
  }
}

export function getAllModules(): ModuleDescriptor[] {
  return registry.slice();
}

export function getModuleById(id: string): ModuleDescriptor | undefined {
  return registry.find((m) => m.id === id);
}
