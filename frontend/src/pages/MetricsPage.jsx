// src/pages/MetricsPage.jsx
import { useEffect, useState } from 'react';
import { metricsAPI, mlAPI } from '../services/api';
import { LEARNED_MODELS, MODEL_META, fmt, fmtPct } from '../constants/modelConfig';
import { StatBox } from '../components/ui';

const pct = (v) => (v == null ? '—' : `${fmt(v)}%`);

export default function MetricsPage() {
  const [records,  setRecords]  = useState([]);
  const [summary,  setSummary]  = useState(null);
  const [mlSummary, setMlSummary] = useState(null);
  const [filter,   setFilter]   = useState({ type:'', pattern:'bitbrains_trace' });
  const [loading,  setLoading]  = useState(true);

  useEffect(() => {
    Promise.all([
      metricsAPI.list({ pattern: 'bitbrains_trace' }),
      metricsAPI.summary(),
      mlAPI.status(),
    ]).then(([r, s, m]) => {
      setRecords(r.data);
      setSummary(s.data);
      setMlSummary(m.data);
    }).catch(console.error)
      .finally(() => setLoading(false));
  }, []);

  const handleFilter = () => {
    const params = {};
    if (filter.type)    params.type    = filter.type;
    if (filter.pattern) params.pattern = filter.pattern;
    metricsAPI.list(params).then(r => setRecords(r.data));
  };

  const overall = summary?.overall;
  const react   = summary?.reactive;
  const pred    = summary?.predictive;

  return (
    <div>
      <div className="page-header">
        <div className="page-title">Metrics</div>
        <div className="page-subtitle">
          Totals across every scheduler run made from this dashboard (Scheduler Lab, API). For the
          controlled multi-VM comparison see Results.
        </div>
      </div>

      {loading ? (
        <div className="empty-state"><span className="loading-spinner"/></div>
      ) : (
        <>
          {/* Summary KPIs */}
          {summary && (
            <div className="card" style={{ marginBottom: 24 }}>
              <div className="section-title">Global Summary</div>
              <div className="grid-3" style={{ marginBottom: 16 }}>
                <StatBox label="Total scheduler runs" value={overall?.total_runs} />
                <StatBox label="Avg unmet demand" value={pct(overall?.avg_sla_violation)} color="var(--red)" />
                <StatBox label="Avg overload rate (>80%)" value={pct(overall?.avg_overload)} />
                <StatBox label="Avg CPU utilisation" value={pct(overall?.avg_cpu)} />
                <StatBox label="Avg memory utilisation" value={pct(overall?.avg_memory)} />
                <StatBox label="Avg capacity (units)" value={fmt(overall?.avg_capacity)} />
              </div>

              {mlSummary && (
                <div style={{ margin: '12px 0 20px' }}>
                  <div style={{ fontWeight: 700, marginBottom: 8 }}>Forecast models — test-period MAE on the training VM</div>
                  <div className="grid-4">
                    {LEARNED_MODELS.map(k => (
                      <StatBox key={k} label={MODEL_META[k].label}
                               value={fmt(mlSummary[k]?.mae, 3)}
                               sub={`skill ${fmtPct(mlSummary[k]?.skill)} · hit ±5pp ${fmtPct(mlSummary[k]?.accuracy)}`} />
                    ))}
                  </div>
                </div>
              )}

              <div className="grid-2">
                <div>
                  <div style={{ fontWeight:700, color:'var(--text-secondary)', fontSize:13, marginBottom:8 }}>
                    Reactive (Baseline)
                  </div>
                  <div className="grid-3">
                    <StatBox label="Runs"         value={react?.total_runs} />
                    <StatBox label="Avg unmet demand" value={pct(react?.avg_sla_violation)} />
                    <StatBox label="Avg overload" value={pct(react?.avg_overload)} />
                    <StatBox label="Avg CPU"      value={pct(react?.avg_cpu)} />

                    <StatBox label="Avg capacity" value={fmt(react?.avg_capacity)} />
                  </div>
                </div>
                <div>
                  <div style={{ fontWeight:700, color:'var(--text-secondary)', fontSize:13, marginBottom:8 }}>
                    Predictive (Proposed)
                  </div>
                  <div className="grid-3">
                    <StatBox label="Runs"         value={pred?.total_runs} />
                    <StatBox label="Avg unmet demand" value={pct(pred?.avg_sla_violation)} />
                    <StatBox label="Avg overload" value={pct(pred?.avg_overload)} />
                    <StatBox label="Avg CPU"      value={pct(pred?.avg_cpu)} />

                    <StatBox label="Avg capacity" value={fmt(pred?.avg_capacity)} />
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Filter + table */}
          <div className="card">
            <div style={{ display:'flex', gap:12, marginBottom:16, alignItems:'flex-end', flexWrap:'wrap' }}>
              <div>
                <label className="form-label">Scheduler Type</label>
                <select className="form-control" style={{width:180}}
                  value={filter.type} onChange={e=>setFilter(f=>({...f, type:e.target.value}))}>
                  <option value="">All</option>
                  <option value="reactive">Reactive</option>
                  <option value="predictive">Predictive</option>
                  <option value="oracle">Oracle</option>
                </select>
              </div>
              <div>
                <label className="form-label">Pattern</label>
                <select className="form-control" style={{width:160}}
                  value={filter.pattern} onChange={e=>setFilter(f=>({...f, pattern:e.target.value}))}>
                  <option value="">All</option>
                  <option value="bitbrains_trace">Bitbrains GWA-T-12</option>
                </select>
              </div>
              <button className="btn btn-outline" onClick={handleFilter}>Apply Filter</button>
            </div>

            <div className="section-title" style={{display:'flex',justifyContent:'space-between'}}>
              <span>Run Records</span>
              <span className="badge badge-blue">{records.length} records</span>
            </div>

            {records.length === 0 ? (
              <div className="empty-state">
                <span className="empty-state-icon">—</span>
                <span>No scheduler runs yet — run a comparison first.</span>
              </div>
            ) : (
              <div className="table-wrap">
                <table style={{ minWidth: 1100 }}>
                  <thead>
                    <tr>
                      <th>ID</th><th>Type</th><th>Model</th><th>Target</th><th>Steps</th>
                      <th>Unmet %</th><th>Overload %</th><th>Avg CPU</th><th>Avg Memory</th>
                      <th>Avg Cap</th><th>↑ Up</th><th>↓ Down</th><th>Created</th>
                    </tr>
                  </thead>
                  <tbody>
                    {records.map(r => (
                      <tr key={r.id}>
                        <td>#{r.id}</td>
                        <td>
                          <span className={`badge ${r.scheduler_type==='reactive'?'badge-red':r.scheduler_type==='oracle'?'badge-blue':'badge-green'}`}>
                            {r.scheduler_type}
                          </span>
                        </td>
                        <td>{MODEL_META[r.forecast_model]?.label ?? '—'}{r.use_margin ? ' + margin' : ''}</td>
                        <td>{Math.round((r.target_util ?? 0.7) * 100)}%</td>
                        <td>{r.steps}</td>
                        <td style={{ color: r.sla_violations > 0 ? 'var(--red)' : 'var(--green)', fontWeight: 600 }}>
                          {fmt(r.sla_violation_rate)}%
                        </td>
                        <td>{fmt(r.overload_rate, 1)}%</td>
                        <td>{fmt(r.avg_cpu, 1)}%</td>
                        <td>{fmt(r.avg_memory, 1)}%</td>
                        <td>{fmt(r.avg_capacity, 1)}</td>
                        <td>{r.scale_up_count}</td>
                        <td>{r.scale_down_count}</td>
                        <td style={{ fontSize: 12 }}>{new Date(r.created_at).toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
