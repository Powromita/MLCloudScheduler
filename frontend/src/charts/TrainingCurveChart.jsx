// src/charts/TrainingCurveChart.jsx — train / validation loss per epoch
import { Line } from 'react-chartjs-2';
import {
  Chart as ChartJS, CategoryScale, LinearScale, PointElement, LineElement, Tooltip, Legend,
} from 'chart.js';
import { bestEpoch } from '../constants/modelConfig';

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Tooltip, Legend);

export default function TrainingCurveChart({ history }) {
  if (!Array.isArray(history) || !history.length) return null;
  const best = bestEpoch(history);
  const labels = history.map(h => h.epoch);
  const bestPoint = history.map(h => (h.epoch === best ? h.val_loss : null));

  return (
    <div style={{ height: 300 }}>
      <Line
        data={{
          labels,
          datasets: [
            { label: 'Training loss', data: history.map(h => h.train_loss), borderColor: '#a78bfa',
              backgroundColor: '#a78bfa', borderWidth: 1.8, pointRadius: 0 },
            { label: 'Validation loss', data: history.map(h => h.val_loss), borderColor: '#4ade80',
              backgroundColor: '#4ade80', borderWidth: 1.8, pointRadius: 0 },
            { label: `Best epoch (${best})`, data: bestPoint, borderColor: '#fbbf24',
              backgroundColor: '#fbbf24', pointRadius: 6, pointStyle: 'circle', showLine: false },
          ],
        }}
        options={{
          responsive: true, maintainAspectRatio: false,
          interaction: { mode: 'index', intersect: false },
          plugins: {
            legend: { labels: { color: '#9a9a9a', font: { size: 11, family: 'Inter' }, boxWidth: 12 } },
            tooltip: { backgroundColor: '#111', borderColor: '#2a2a2a', borderWidth: 1 },
          },
          scales: {
            x: { title: { display: true, text: 'Epoch', color: '#666' },
                 grid: { color: '#1a1a1a' }, ticks: { color: '#555', maxTicksLimit: 15 } },
            y: { title: { display: true, text: 'Loss (quantile / pinball)', color: '#666' },
                 grid: { color: '#1a1a1a' }, ticks: { color: '#555' } },
          },
        }}
      />
    </div>
  );
}
