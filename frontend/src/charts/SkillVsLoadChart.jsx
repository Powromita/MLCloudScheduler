// src/charts/SkillVsLoadChart.jsx — skill vs persistence against VM load level
import { Scatter } from 'react-chartjs-2';
import {
  Chart as ChartJS, LinearScale, PointElement, LineElement, Tooltip, Legend,
} from 'chart.js';
import { CHART_COLORS, MODEL_META, skillVsLoadPoints } from '../constants/modelConfig';

ChartJS.register(LinearScale, PointElement, LineElement, Tooltip, Legend);

export default function SkillVsLoadChart({ perVm, models = ['lstm', 'gbr', 'combined'] }) {
  const series = models
    .map(m => ({ m, points: skillVsLoadPoints(perVm, m).map(p => ({ ...p, y: p.y * 100 })) }))
    .filter(s => s.points.length);
  if (!series.length) return null;
  const xs = series.flatMap(s => s.points.map(p => p.x));
  const zeroLine = { label: 'Persistence (0%)', data: [{ x: 0, y: 0 }, { x: Math.max(100, ...xs), y: 0 }],
                     type: 'line', borderColor: '#e05d5d', borderWidth: 1, borderDash: [4, 4], pointRadius: 0 };

  return (
    <div style={{ height: 340 }}>
      <Scatter
        data={{
          datasets: [
            ...series.map(({ m, points }) => ({
              label: MODEL_META[m]?.label ?? m, data: points,
              backgroundColor: CHART_COLORS[m], borderColor: CHART_COLORS[m], pointRadius: 4,
            })),
            zeroLine,
          ],
        }}
        options={{
          responsive: true, maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: '#9a9a9a', font: { size: 11, family: 'Inter' }, boxWidth: 10 } },
            tooltip: {
              backgroundColor: '#111', borderColor: '#2a2a2a', borderWidth: 1,
              callbacks: {
                label: (ctx) => (ctx.raw?.vm
                  ? `${ctx.dataset.label} · VM ${ctx.raw.vm}: CPU ${ctx.raw.x.toFixed(1)}%, skill ${ctx.raw.y.toFixed(1)}%`
                  : ctx.dataset.label),
              },
            },
          },
          scales: {
            x: { title: { display: true, text: 'VM mean CPU in the test period (%)', color: '#666' },
                 min: 0, max: 100, grid: { color: '#1a1a1a' }, ticks: { color: '#555' } },
            y: { title: { display: true, text: 'Skill vs persistence (%)  ↑ better', color: '#666' },
                 grid: { color: '#1a1a1a' }, ticks: { color: '#555' } },
          },
        }}
      />
    </div>
  );
}
