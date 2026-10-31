// src/charts/ExplainChart.jsx — recent CPU history with CNN-BiLSTM attention bars and the forecast
import { Chart } from 'react-chartjs-2';
import {
  BarController, BarElement, CategoryScale, Chart as ChartJS, Filler, Legend,
  LineController, LineElement, LinearScale, PointElement, Tooltip,
} from 'chart.js';
import { CHART_COLORS, explainSeries } from '../constants/modelConfig';

ChartJS.register(BarController, BarElement, CategoryScale, Filler, Legend, LineController,
  LineElement, LinearScale, PointElement, Tooltip);

export default function ExplainChart({ explain }) {
  const s = explainSeries(explain, 'cpu');
  if (!s) return null;
  return (
    <div style={{ height: 300 }}>
      <Chart type="bar" data={{
        labels: s.labels,
        datasets: [
          { type: 'line', label: 'CPU history', data: s.history, borderColor: CHART_COLORS.actual,
            borderWidth: 2, pointRadius: 0, yAxisID: 'y', order: 1 },
          ...(explain.p90?.cpu ? [{ type: 'line', label: 'Forecast P90', data: s.p90,
            borderColor: 'rgba(167,123,243,0.7)', borderDash: [4, 3], borderWidth: 1.5, pointRadius: 2,
            yAxisID: 'y', order: 1 }] : []),
          { type: 'line', label: 'Forecast P50', data: s.p50, borderColor: CHART_COLORS.lstm,
            borderWidth: 2, pointRadius: 2, yAxisID: 'y', order: 1 },
          { type: 'bar', label: 'Attention weight', data: s.attention,
            backgroundColor: 'rgba(224,179,65,0.35)', yAxisID: 'att', order: 2, barPercentage: 1, categoryPercentage: 1 },
        ],
      }} options={{
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: { legend: { labels: { color: '#9a9a9a', font: { size: 11 } } } },
        scales: {
          x: { title: { display: true, text: 'Steps relative to now (5 min each)', color: '#666' },
               ticks: { color: '#555', maxTicksLimit: 15 }, grid: { color: '#1a1a1a' } },
          y: { title: { display: true, text: 'CPU %', color: '#666' }, ticks: { color: '#555' },
               grid: { color: '#1a1a1a' }, suggestedMin: 0 },
          att: { position: 'right', title: { display: true, text: 'Attention', color: '#666' },
                 ticks: { color: '#555' }, grid: { display: false }, beginAtZero: true },
        },
      }} />
    </div>
  );
}
