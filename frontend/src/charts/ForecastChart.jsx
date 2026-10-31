// src/charts/ForecastChart.jsx — actual CPU vs each model's forecast
import { forwardRef } from 'react';
import { Line } from 'react-chartjs-2';
import {
  Chart as ChartJS, CategoryScale, LinearScale, PointElement,
  LineElement, Tooltip, Legend, Filler,
} from 'chart.js';
import { ALL_MODELS, CHART_COLORS, MODEL_META } from '../constants/modelConfig';

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Tooltip, Legend, Filler);

/**
 * data: { timestamps, actual, horizon_minutes, <model>: [...] } from /api/ml/compare-models/
 * visibleModels: optional list of keys to draw ('actual' plus model names)
 */
const ForecastChart = forwardRef(function ForecastChart({ data, chartData, visibleModels }, ref) {
  const d = data || chartData;
  if (!d?.timestamps) return null;
  const show = (k) => !visibleModels || visibleModels.includes(k);

  const datasets = [];
  if (show('actual')) {
    datasets.push({ label: 'Actual CPU', data: d.actual, borderColor: CHART_COLORS.actual,
                    backgroundColor: CHART_COLORS.actual, borderWidth: 2, pointRadius: 0 });
  }
  for (const m of ALL_MODELS) {
    if (!show(m) || !d[m]?.length) continue;
    if (m === 'lstm' && d.lstm_p90?.length) {
      // P90 upper forecast, shaded down to the P50 line pushed right after it
      datasets.push({
        label: `${MODEL_META.lstm.label} P90 (upper)`, data: d.lstm_p90,
        borderColor: 'rgba(167,123,243,0.6)', backgroundColor: 'rgba(167,123,243,0.15)',
        borderWidth: 1, borderDash: [3, 3], pointRadius: 0, fill: '+1',
      });
    }
    datasets.push({
      label: MODEL_META[m].label, data: d[m], borderColor: CHART_COLORS[m],
      backgroundColor: CHART_COLORS[m], borderWidth: 1.5, pointRadius: 0,
      borderDash: MODEL_META[m].baseline ? [4, 3] : [],
    });
  }

  return (
    <div style={{ height: 350 }}>
      <Line
        ref={ref}
        data={{ labels: d.timestamps, datasets }}
        options={{
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: '#9a9a9a', font: { family: 'Inter', size: 11, weight: 600 },
                                usePointStyle: true, pointStyle: 'line', padding: 16 } },
            tooltip: { backgroundColor: '#111', titleColor: '#e5e5e5', bodyColor: '#9a9a9a',
                       borderColor: '#2a2a2a', borderWidth: 1 },
          },
          scales: {
            x: { title: { display: true, text: 'Step in test slice (5 min each)', color: '#666' },
                 ticks: { color: '#555', font: { size: 10 }, maxTicksLimit: 12 }, grid: { color: '#1a1a1a' } },
            y: { title: { display: true, text: `CPU % (forecast ${d.horizon_minutes ?? 25} min ahead)`, color: '#666' },
                 ticks: { color: '#555', font: { size: 10 } }, grid: { color: '#1a1a1a' }, suggestedMin: 0 },
          },
          interaction: { intersect: false, mode: 'index' },
        }}
      />
    </div>
  );
});

export default ForecastChart;
