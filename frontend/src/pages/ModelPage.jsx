// src/pages/ModelPage.jsx — the proposed CNN-BiLSTM: architecture, training, ablation
import { useEffect, useState } from 'react';
import { Bar } from 'react-chartjs-2';
import {
  Chart as ChartJS, CategoryScale, LinearScale, BarElement, Tooltip, Legend,
} from 'chart.js';
import { mlAPI } from '../services/api';
import ArchitectureDiagram from '../charts/ArchitectureDiagram';
import TrainingCurveChart from '../charts/TrainingCurveChart';
import ExplainPanel from '../components/ExplainPanel';
import { ablationRows, bestEpoch, fmt, fmtPct } from '../constants/modelConfig';
import { Callout, Loading, PageHeader, StatBox } from '../components/ui';

ChartJS.register(CategoryScale, LinearScale, BarElement, Tooltip, Legend);

const DESIGN = [
  ['Residual target',
   'The network predicts the change from the last observed value, not the level. "No change" (persistence) is the starting point, so the model only has to learn departures from it.'],
  ['Per-window normalisation (RevIN)',
   'Each input window is shifted by its mean and scaled by its spread, and the output is mapped back. The model learns the shape of load changes rather than one VM\'s typical level, which matters when a VM runs at 5% CPU and another at 85%.'],
  ['Multi-VM training',
   'Training windows come from the training segments of several VMs, not just one. The 30 evaluation VMs are kept out of training entirely.'],
  ['Quantile heads (P50 and P90)',
   'Two outputs per step: the median and the 90th percentile, trained with pinball loss. P90 says how high demand could plausibly go, which is what a scheduler needs to avoid unmet demand.'],
];

function AblationChart({ rows }) {
  const valid = rows.filter(r => r.test_mae_mean != null);
  if (!valid.length) return null;
  return (
    <div style={{ height: 260 }}>
      <Bar
        data={{
          labels: valid.map(r => r.name),
          datasets: [{
            label: 'Test MAE (pp, mean over VMs)',
            data: valid.map(r => r.test_mae_mean),
            backgroundColor: valid.map(r => (r.name === 'full' ? 'rgba(167,139,250,0.85)' : 'rgba(120,120,120,0.6)')),
            borderRadius: 4,
          }],
        }}
        options={{
          responsive: true, maintainAspectRatio: false,
          plugins: { legend: { display: false },
                     tooltip: { backgroundColor: '#111', borderColor: '#2a2a2a', borderWidth: 1 } },
          scales: {
            x: { grid: { display: false }, ticks: { color: '#9a9a9a' } },
            y: { title: { display: true, text: 'MAE ↓', color: '#666' }, grid: { color: '#1a1a1a' },
                 ticks: { color: '#555' }, beginAtZero: true },
          },
        }}
      />
    </div>
  );
}

export default function ModelPage() {
  const [status, setStatus] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.allSettled([mlAPI.status(), mlAPI.experimentResults()]).then(([s, r]) => {
      if (s.status === 'fulfilled') setStatus(s.value.data);
      if (r.status === 'fulfilled') setResults(r.value.data);
      setLoading(false);
    });
  }, []);

  const lstm = status?.lstm;
  const training = lstm?.extra_info?.training || {};
  const history = training.history;
  const best = training.best_epoch ?? bestEpoch(history);
  const ablation = ablationRows(results?.ablation);
  const f = results?.forecast?.lstm;
  const nVms = results?.meta?.n_vms;

  return (
    <div>
      <PageHeader title="CNN-BiLSTM — proposed model"
        subtitle="Architecture, how it is trained, and which parts actually matter (ablation)." />

      <div className="card">
        <div className="section-title">Architecture</div>
        <ArchitectureDiagram />
        <div className="text-muted" style={{ fontSize: 12, marginTop: 10 }}>
          Input: the last 45 five-minute steps of CPU, memory, network and disk (the API passes 64; the model reads the last 45). Output: P50 and P90
          forecasts for the next 5 steps (5–25 minutes) of all four resources.
        </div>
      </div>

      {loading ? <Loading /> : (
        <>
          {lstm?.mae != null && (
            <div className="grid-4" style={{ marginBottom: 24 }}>
              <StatBox label="Test MAE (training VM)" value={fmt(lstm.mae, 3)} sub="percentage points" />
              <StatBox label="Skill vs persistence" value={fmtPct(lstm.skill)}
                       color={lstm.skill > 0 ? 'var(--green)' : 'var(--red)'} sub="training VM, test period" />
              {f ? (
                <StatBox label={`Skill across ${nVms} VMs`} value={fmtPct(f.skill_mean)}
                         sub={`beats persistence on ${f.beats_persistence_vms}/${nVms}`}
                         color={f.skill_mean > 0 ? 'var(--green)' : 'var(--red)'} />
              ) : <StatBox label="Across VMs" value="—" sub="run make experiments" />}
              <StatBox label="P90 coverage"
                       value={results?.interval?.lstm?.coverage_p90 != null ? fmtPct(results.interval.lstm.coverage_p90) : '—'}
                       sub="share of actuals ≤ P90 (target 90%)" />
            </div>
          )}

          <div className="card">
            <div className="section-title">Training curve</div>
            {history?.length ? (
              <>
                <TrainingCurveChart history={history} />
                <div className="grid-4" style={{ marginTop: 16 }}>
                  <StatBox label="Best epoch" value={best ?? '—'} sub={`of ${history.length} run (early stopping)`} />
                  <StatBox label="Training VMs" value={training.train_vms ?? '—'} />
                  <StatBox label="Training windows" value={training.train_windows?.toLocaleString() ?? '—'} />
                  <StatBox label="Validation windows" value={training.val_windows?.toLocaleString() ?? '—'} />
                </div>
                <div className="text-muted" style={{ fontSize: 12, marginTop: 10 }}>
                  Weights are kept from the epoch with the lowest validation loss; training stops when it has
                  not improved for 15 epochs. Validation data never trains the weights.
                </div>
              </>
            ) : (
              <Callout tone="warn">No training history yet — retrain the model (<code className="mono">make train</code>).</Callout>
            )}
          </div>

          <div className="card">
            <div className="section-title">Ablation study</div>
            <div className="prose" style={{ marginBottom: 12 }}>
              <p>An ablation removes one part of the model at a time and retrains it, to show how much each part
                contributes. If removing a part makes the error go up, that part is doing useful work.</p>
            </div>
            {ablation.length ? (
              <>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr><th>Variant</th><th>What changed</th><th>Val MAE</th><th>Test MAE ↓</th><th>95% CI</th>
                          <th>Δ vs full</th><th>Skill</th><th>Beats persistence</th></tr>
                    </thead>
                    <tbody>
                      {ablation.map(v => (
                        <tr key={v.name} className={v.name === 'full' ? 'row-highlight' : ''}>
                          <td style={{ fontWeight: 700 }}>{v.name}</td>
                          <td style={{ fontSize: 12, color: 'var(--text-muted)' }}>{v.description}</td>
                          <td className="metric-value">{fmt(v.val_mae, 3)}</td>
                          <td className="metric-value">{fmt(v.test_mae_mean, 3)}</td>
                          <td className="mono text-muted">
                            {v.test_mae_ci95 ? `[${fmt(v.test_mae_ci95[0])}, ${fmt(v.test_mae_ci95[1])}]` : ''}
                          </td>
                          <td className={`metric-value ${v.delta_mae > 0 ? 'text-bad' : v.delta_mae < 0 ? 'text-good' : ''}`}>
                            {v.name === 'full' ? '—' : `${v.delta_mae > 0 ? '+' : ''}${fmt(v.delta_mae, 3)}`}
                          </td>
                          <td className="metric-value">{fmtPct(v.skill_mean)}</td>
                          <td>{v.beats_persistence_vms != null ? `${v.beats_persistence_vms}/${v.n_vms}` : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div style={{ marginTop: 16 }}><AblationChart rows={ablation} /></div>
                {results?.ablation?.metric_note && (
                  <div className="text-muted" style={{ fontSize: 12, marginTop: 8 }}>{results.ablation.metric_note}</div>
                )}
              </>
            ) : (
              <Callout tone="warn">Ablation results are not generated yet.</Callout>
            )}
          </div>
        </>
      )}

      <ExplainPanel />

      <div className="card">
        <div className="section-title">Design choices</div>
        <div className="grid-2">
          {DESIGN.map(([title, text]) => (
            <div key={title} className="stat-box" style={{ textAlign: 'left' }}>
              <div style={{ fontWeight: 700, marginBottom: 6, color: 'var(--text-primary)' }}>{title}</div>
              <div style={{ fontSize: 12, color: 'var(--text-muted)', lineHeight: 1.7 }}>{text}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
