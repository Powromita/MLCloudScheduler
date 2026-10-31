// src/components/PerResourceAccuracy.jsx — MAE per resource per model (table + grouped bars)
import { Bar } from 'react-chartjs-2';
import {
  Chart as ChartJS, BarElement, CategoryScale, Legend, LinearScale, Tooltip,
} from 'chart.js';
import { CHART_COLORS, MODEL_META, RESOURCES, fmt, perResourceRows } from '../constants/modelConfig';
import { RoleBadge } from './ui';

ChartJS.register(BarElement, CategoryScale, LinearScale, Legend, Tooltip);

export default function PerResourceAccuracy({ forecast, showChart = true }) {
  const rows = perResourceRows(forecast);
  if (!rows.length) return null;
  const best = Object.fromEntries(RESOURCES.map(r => [r.key, Math.min(...rows.map(x => x[r.key] ?? Infinity))]));

  return (
    <>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>Model</th>{RESOURCES.map(r => <th key={r.key}>{r.label} MAE ↓</th>)}</tr>
          </thead>
          <tbody>
            {rows.map(row => (
              <tr key={row.model}>
                <td style={{ fontWeight: 700, color: MODEL_META[row.model]?.color }}>
                  {row.label} <RoleBadge model={row.model} />
                </td>
                {RESOURCES.map(r => (
                  <td key={r.key} className={`metric-value ${row[r.key] === best[r.key] ? 'text-good' : ''}`}>
                    {fmt(row[r.key], 2)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {showChart && (
        <div style={{ height: 260, marginTop: 16 }} className="no-print">
          <Bar
            data={{
              labels: RESOURCES.map(r => r.label),
              datasets: rows.map(row => ({
                label: row.label,
                data: RESOURCES.map(r => row[r.key]),
                backgroundColor: CHART_COLORS[row.model] || '#888',
              })),
            }}
            options={{
              responsive: true, maintainAspectRatio: false,
              plugins: { legend: { labels: { color: '#9a9a9a', font: { size: 11 } } } },
              scales: {
                x: { ticks: { color: '#888' }, grid: { display: false } },
                y: { title: { display: true, text: 'MAE (percentage points)', color: '#666' },
                     ticks: { color: '#666' }, grid: { color: '#1a1a1a' }, beginAtZero: true },
              },
            }}
          />
        </div>
      )}
      <div className="text-muted" style={{ fontSize: 12, marginTop: 8 }}>
        CPU drives most scaling decisions: memory, network and disk are low on most VMs, so their errors are
        small in absolute terms. Lowest error per resource is green.
      </div>
    </>
  );
}
