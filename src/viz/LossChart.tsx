import React, { useEffect, useRef } from 'react';
import {
  Chart,
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  CategoryScale,
  Legend,
  Tooltip,
  Filler,
} from 'chart.js';

Chart.register(
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  CategoryScale,
  Legend,
  Tooltip,
  Filler,
);

export interface ChartSeries {
  label: string;
  data: number[];
  color: string;
  dashed?: boolean;
  fill?: boolean;
}

interface LossChartProps {
  title: string;
  series: ChartSeries[];
  labels?: Array<number | string>;
  yMin?: number;
  yMax?: number;
  height?: number;
  isDark: boolean;
}

export const LossChart: React.FC<LossChartProps> = ({
  title,
  series,
  labels,
  yMin,
  yMax,
  height = 148,
  isDark,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const chartRef = useRef<Chart<'line'> | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (chartRef.current) {
      chartRef.current.destroy();
    }

    const tickColor = isDark ? '#94a3b8' : '#475569';
    const gridColor = isDark ? 'rgba(148, 163, 184, 0.14)' : 'rgba(15, 23, 42, 0.08)';

    chartRef.current = new Chart(canvas, {
      type: 'line',
      data: {
        labels: [],
        datasets: series.map((s) => ({
          label: s.label,
          data: s.data,
          borderColor: s.color,
          backgroundColor: s.fill ? `${s.color}22` : 'transparent',
          borderWidth: 2,
          borderDash: s.dashed ? [5, 4] : undefined,
          pointRadius: 0,
          tension: 0.25,
          fill: Boolean(s.fill),
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: {
            display: series.length > 1,
            labels: {
              color: tickColor,
              boxWidth: 10,
              boxHeight: 10,
              font: { size: 10 },
            },
          },
          tooltip: {
            enabled: true,
            backgroundColor: isDark ? '#0f172a' : '#1e293b',
            titleFont: { size: 10 },
            bodyFont: { size: 10 },
          },
        },
        scales: {
          x: {
            ticks: { color: tickColor, maxTicksLimit: 5, font: { size: 9 } },
            grid: { display: false },
          },
          y: {
            min: yMin,
            max: yMax,
            ticks: { color: tickColor, maxTicksLimit: 4, font: { size: 9 } },
            grid: { color: gridColor },
          },
        },
      },
    });

    return () => {
      chartRef.current?.destroy();
      chartRef.current = null;
    };
  }, [isDark, series.length, yMin, yMax]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;
    const maxLen = series.reduce((m, s) => Math.max(m, s.data.length), 0);
    chart.data.labels = labels ?? Array.from({ length: maxLen }, (_, i) => i + 1);
    series.forEach((s, idx) => {
      if (chart.data.datasets[idx]) {
        const ds = chart.data.datasets[idx];
        ds.data = s.data;
        ds.label = s.label;
        ds.borderColor = s.color;
        ds.backgroundColor = s.fill ? `${s.color}22` : 'transparent';
        ds.fill = Boolean(s.fill);
        ds.borderDash = s.dashed ? [5, 4] : undefined;
      }
    });
    chart.update('none');
  }, [series, labels]);

  return (
    <div className="w-full">
      <div className="flex items-center justify-between mb-1">
        <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
          {title}
        </span>
        {series[0]?.data.length > 0 && (
          <span className="text-[11px] font-mono font-semibold text-slate-700 dark:text-slate-200">
            {series[0].data[series[0].data.length - 1].toFixed(3)}
          </span>
        )}
      </div>
      <div style={{ height }} className="w-full">
        <canvas ref={canvasRef} />
      </div>
    </div>
  );
};
