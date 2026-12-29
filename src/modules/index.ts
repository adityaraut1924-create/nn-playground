import { annModule } from './ann';
import { lstmModule } from './lstm';
import { getAllModules, getModuleById, registerModule } from './registry';
import { rnnModule } from './rnn';

// Self-register built-in rooms.
// To add CNN or Transformer later: create src/modules/<name>/ and call registerModule() here.
registerModule(annModule);
registerModule(rnnModule);
registerModule(lstmModule);

export { getAllModules, getModuleById, registerModule };
export type { ModuleDescriptor, ControlPanelProps, DatasetDescriptor } from './registry';
