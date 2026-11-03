// src/charts/ResourceCapacityCharts.jsx — demand, forecast and capacity for all four resources
import {
  Chart as ChartJS, CategoryScale, LinearScale,
  PointElement, LineElement, Filler, Legend, Tooltip,
} from 'chart.js';
import { Line } from 'react-chartjs-2';
import { CHART_COLORS, RESOURCES } from '../constants/modelConfig';

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Filler, Legend, Tooltip);

const CAPACITY_PER_UNIT = 10;

/**
 * demand:   {cpu: [...], memory: [...], network: [...], disk: [...]}  (0–100)
 * forecast: same shape, optional — the model's forecast made 5 minutes earlier
 * runs:     [{ key: 'reactive' | 'predictive' | 'oracle', label, capacity: [units] }]
 * Each capacity unit serves 10 points of every resource, so the same capacity
 * line is drawn against each resource's demand.
 */
export function ResourceCapacityCharts({ demand, forecast, runs, forecastLabel = 'Forecast (5 min ahead)' }) {
  if (!demand) return null;
  const valid = (runs || []).filter(r => r?.capacity?.length);
  return (
    <div className="grid-2">
      {RESOURCES.map(({ key, label }) => (
        <ResourceChart key={key} title={label} demand={demand[key] || []}
                       forecast={forecast?.[key]} runs={valid} forecastLabel={forecastLabel} />
      ))}
    </div>
  );
}

function ResourceChart({ title, demand, forecast, runs, forecastLabel }) {
  const labels = demand.map((_, i) => i);
  const datasets = [{
    label: `${title} demand`,
    data: demand,
    borderColor: CHART_COLORS.actual, backgroundColor: 'rgba(255,255,255,0.06)',
    borderWidth: 1.5, pointRadius: 0, fill: true, tension: 0.15, order: 5,
  }];
  if (forecast?.some(v => v != null)) {
    datasets.push({
      label: forecastLabel, data: forecast,
      borderColor: CHART_COLORS.lstm, borderWidth: 1.5, borderDash: [4, 3], pointRadius: 0, order: 4,
    });
  }
  for (const r of runs) {
    const cap = r.capacity.map(u => u * CAPACITY_PER_UNIT);
    datasets.push({
      label: `${r.label} capacity`, data: cap,
      borderColor: CHART_COLORS[r.key] || '#888', borderWidth: 2, pointRadius: 0, stepped: true,
      borderDash: r.key === 'oracle' ? [5, 4] : [], order: 2,
    });
    if (r.key !== 'oracle') {
      // Mark the steps where this scheduler left demand unmet.
      datasets.push({
        label: `${r.label}: unmet`, showLine: false, order: 1,
        data: demand.map((d, i) => (d > cap[i] ? d : null)),
        pointRadius: 3.5, pointStyle: r.key === 'reactive' ? 'crossRot' : 'circle',
        borderColor: CHART_COLORS[r.key], backgroundColor: CHART_COLORS[r.key],
      });
    }
  }
  const unmet = runs.filter(r => r.key !== 'oracle').map(r => {
    const n = demand.filter((d, i) => d > r.capacity[i] * CAPACITY_PER_UNIT).length;
    return `${r.label}: ${n} unmet`;
  }).join(' · ');

  return (
    <div style={{ minWidth: 0 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
        <span style={{ fontWeight: 700, fontSize: 13 }}>{title}</span>
        {unmet && <span className="text-muted" style={{ fontSize: 11 }}>{unmet}</span>}
      </div>
      <div style={{ height: 240, position: 'relative' }}>
        <Line data={{ labels, datasets }} options={{
          responsive: true, maintainAspectRatio: false, animation: false,
          interaction: { mode: 'index', intersect: false },
          plugins: {
            legend: { labels: { color: '#9a9a9a', font: { size: 10, family: 'Inter' }, boxWidth: 10,
                                filter: item => !item.text.endsWith('unmet') } },
            tooltip: { backgroundColor: '#111', borderColor: '#2a2a2a', borderWidth: 1 },
          },
          scales: {
            x: { title: { display: true, text: 'Step (5 min)', color: '#666' },
                 grid: { color: '#1a1a1a' }, ticks: { color: '#555', maxTicksLimit: 10 } },
            y: { title: { display: true, text: 'Demand / capacity (points)', color: '#666' },
                 grid: { color: '#1a1a1a' }, ticks: { color: '#555' }, suggestedMin: 0, suggestedMax: 100 },
          },
        }} />
      </div>
    </div>
  );
}

/** Small preview of the four input series. */
export function InputPreviewChart({ series, historySteps = 0 }) {
  if (!series) return null;
  const n = Math.max(...RESOURCES.map(r => series[r.key]?.length || 0));
  const labels = Array.from({ length: n }, (_, i) => i - historySteps);
  const colors = { cpu: '#4f8ef7', memory: '#a77bf3', network: '#e0b341', disk: '#3fbf7f' };
  const datasets = RESOURCES.map(({ key, label }) => ({
    label, data: series[key], borderColor: colors[key], borderWidth: 1.5, pointRadius: 0, tension: 0.15,
  }));
  return (
    <div style={{ height: 200 }}>
      <Line data={{ labels, datasets }} options={{
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: 'index', intersect: false },
        plugins: { legend: { labels: { color: '#9a9a9a', font: { size: 11, family: 'Inter' }, boxWidth: 12 } } },
        scales: {
          x: { title: { display: true, text: historySteps ? 'Step (negative = history the models read first)' : 'Step (5 min)', color: '#666' },
               grid: { color: '#1a1a1a' }, ticks: { color: '#555', maxTicksLimit: 12 } },
          y: { min: 0, max: 100, title: { display: true, text: 'Usage (0–100)', color: '#666' },
               grid: { color: '#1a1a1a' }, ticks: { color: '#555' } },
        },
      }} />
    </div>
  );
}
