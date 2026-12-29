import React from 'react';

interface SliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  formatValue?: (v: number) => string;
  onChange: (value: number) => void;
  id?: string;
}

export const Slider: React.FC<SliderProps> = ({
  label,
  value,
  min,
  max,
  step = 1,
  formatValue,
  onChange,
  id,
}) => {
  const display = formatValue ? formatValue(value) : String(value);
  return (
    <label htmlFor={id} className="flex flex-col gap-1.5 select-none">
      <div className="flex items-center justify-between text-xs font-medium">
        <span className="text-slate-600 dark:text-slate-300">{label}</span>
        <span className="font-mono font-semibold text-sky-600 dark:text-sky-400">{display}</span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full h-2.5 rounded-lg appearance-none cursor-pointer bg-slate-200 dark:bg-slate-700 accent-sky-500"
      />
    </label>
  );
};
