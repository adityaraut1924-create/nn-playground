import React, { useEffect } from 'react';
import { HashRouter, Link, NavLink, Route, Routes, useParams } from 'react-router-dom';
import { getAllModules } from './modules';
import { ComparePage } from './pages/ComparePage';
import { Home } from './pages/Home';
import { ModulePage } from './pages/ModulePage';
import { useSimulationStore } from './store/simulationStore';

const KeyedModulePage: React.FC = () => {
  const { moduleId = 'ann' } = useParams<{ moduleId: string }>();
  return <ModulePage key={moduleId} />;
};

const NavBar: React.FC = () => {
  const isDark = useSimulationStore((s) => s.isDark);
  const toggleTheme = useSimulationStore((s) => s.toggleTheme);
  const modules = getAllModules();

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark);
  }, [isDark]);

  const linkClass = ({ isActive }: { isActive: boolean }) =>
    `px-3 py-1.5 rounded-lg text-sm font-semibold transition-colors ${
      isActive
        ? 'bg-sky-100 text-sky-700 dark:bg-sky-950/70 dark:text-sky-300'
        : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
    }`;

  return (
    <header className="sticky top-0 z-30 backdrop-blur bg-white/85 dark:bg-slate-950/85 border-b border-slate-200 dark:border-slate-800">
      <div className="max-w-[1600px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-4">
        <Link to="/" className="flex items-center gap-2.5 shrink-0">
          <img
            src={`${import.meta.env.BASE_URL}favicon.svg`}
            alt=""
            className="w-7 h-7 rounded-md"
          />
          <span className="font-extrabold tracking-tight text-slate-900 dark:text-white text-sm sm:text-base">
            NN Playground
          </span>
        </Link>

        <nav className="flex items-center gap-1 overflow-x-auto">
          {modules.map((m) => (
            <NavLink key={m.id} to={`/module/${m.id}`} className={linkClass}>
              {m.shortTitle}
            </NavLink>
          ))}
          <NavLink to="/compare" className={linkClass}>
            Compare
          </NavLink>
        </nav>

        <button
          type="button"
          onClick={toggleTheme}
          aria-label="Toggle light or dark theme"
          className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 border border-slate-200 dark:border-slate-700 shrink-0 transition-colors"
        >
          {isDark ? '☀ Light' : '☾ Dark'}
        </button>
      </div>
    </header>
  );
};

export const App: React.FC = () => {
  return (
    <HashRouter>
      <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100 transition-colors">
        <NavBar />
        <main className="flex-1">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/module/:moduleId" element={<KeyedModulePage />} />
            <Route path="/compare" element={<ComparePage />} />
            <Route path="*" element={<Home />} />
          </Routes>
        </main>
        <footer className="py-4 px-6 border-t border-slate-200 dark:border-slate-800 text-center text-xs text-slate-500 dark:text-slate-400">
          Neural Network Playground · Pure TypeScript engine · Zero backend · Zero external runtime requests
        </footer>
      </div>
    </HashRouter>
  );
};

export default App;
