// src/charts/ComparisonChart.jsx — demand vs each scheduler's capacity over time
import { forwardRef } from 'react';
import {
  Chart as ChartJS, CategoryScale, LinearScale,
  PointElement, LineElement, Filler, Legend, Tooltip,
} from 'chart.js';
import { Line } from 'react-chartjs-2';
import { CHART_COLORS } from '../constants/modelConfig';

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Filler, Legend, Tooltip);

const CAPACITY_PER_UNIT = 10;

/**
 * runs: [{ key: 'reactive' | 'predictive' | 'oracle', label, actions: [...] }]
 * Capacity is drawn in demand units (units × 10) so it sits on the same axis as CPU demand.
 */
export const DemandCapacityChart = forwardRef(function DemandCapacityChart({ runs }, ref) {
  const valid = (runs || []).filter(r => r?.actions?.length);
  if (!valid.length) return null;
  const labels = valid[0].actions.map(a => a.time_step);
  const datasets = [{
    label: 'CPU demand',
    data: valid[0].actions.map(a => a.workload),
    borderColor: CHART_COLORS.actual, backgroundColor: 'rgba(255,255,255,0.05)',
    borderWidth: 1.5, pointRadius: 0, fill: true, tension: 0.2,
  }];
  for (const r of valid) {
    datasets.push({
      label: `${r.label} capacity`,
      data: r.actions.map(a => a.capacity * CAPACITY_PER_UNIT),
      borderColor: CHART_COLORS[r.key] || '#888', borderWidth: 2, pointRadius: 0, stepped: true,
      borderDash: r.key === 'oracle' ? [5, 4] : [],
    });
  }
  return (
    <div style={{ height: 300 }}>
      <Line ref={ref} data={{ labels, datasets }} options={{
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { labels: { color: '#9a9a9a', font: { size: 11, family: 'Inter' }, boxWidth: 12 } },
          tooltip: { backgroundColor: '#111', borderColor: '#2a2a2a', borderWidth: 1 },
        },
        scales: {
          x: { title: { display: true, text: 'Step (5 min)', color: '#666' },
               grid: { color: '#1a1a1a' }, ticks: { color: '#555', maxTicksLimit: 12 } },
          y: { title: { display: true, text: 'CPU demand / capacity (points)', color: '#666' },
               grid: { color: '#1a1a1a' }, ticks: { color: '#555' }, suggestedMin: 0 },
        },
      }} />
    </div>
  );
});
