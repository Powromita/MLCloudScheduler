// src/pages/MetricsPage.jsx
import { useEffect, useState } from 'react';
import { metricsAPI, mlAPI } from '../services/api';

function StatBox({ label, value, color='var(--text-primary)' }) {
  return (
    <div style={{ background:'var(--bg-input)', border:'1px solid var(--border-subtle)',
                  borderRadius:'var(--radius-md)', padding:'14px 18px', textAlign:'center' }}>
      <div style={{ fontSize:11, color:'var(--text-muted)', textTransform:'uppercase',
                    letterSpacing:'0.08em', marginBottom:6 }}>{label}</div>
      <div style={{ fontSize:20, fontWeight:800, color }}>{value ?? '—'}</div>
    </div>
  );
}

export default function MetricsPage() {
  const [records,  setRecords]  = useState([]);
  const [summary,  setSummary]  = useState(null);
  const [mlSummary, setMlSummary] = useState(null);
  const [comparisonHistory, setComparisonHistory] = useState([]);
  const [filter,   setFilter]   = useState({ type:'', pattern:'bitbrains_trace' });
  const [loading,  setLoading]  = useState(true);

  useEffect(() => {
    Promise.all([
      metricsAPI.list({ pattern: 'bitbrains_trace' }),
      metricsAPI.summary(),
      mlAPI.status(),
      mlAPI.comparisonList(),
    ]).then(([r, s, m, c]) => {
      setRecords(r.data);
      setSummary(s.data);
      setMlSummary(m.data);
      setComparisonHistory(c.data || []);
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
  const mlOverall = mlSummary;
  const latestComparison = comparisonHistory?.[0] || null;
  const formatPercent = value => value == null ? '—' : `${(Number(value) <= 1 ? Number(value) * 100 : Number(value)).toFixed(2)}%`;

  return (
    <div>
      <div className="page-header">
        <div className="page-title">Metrics</div>
        <div className="page-subtitle">
          Aggregated performance metrics across all scheduler runs.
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
                <StatBox label="Total Scheduler Runs" value={overall?.total_runs} />
                <StatBox label="Avg Overload Rate" value={overall?.avg_overload?.toFixed(2)+'%'} color="var(--red)" />
                <StatBox label="Avg CPU Usage" value={overall?.avg_cpu?.toFixed(2)+'%'} />
                <StatBox label="Avg Memory Usage" value={overall?.avg_memory?.toFixed(2)+'%'} />
                <StatBox label="Avg Network Usage" value={overall?.avg_network?.toFixed(2)+'%'} />
                <StatBox label="Avg Capacity" value={overall?.avg_capacity?.toFixed(2)} />
              </div>

              {(latestComparison || mlOverall) && (
                <div style={{ marginTop: 12 }}>
                  <div style={{ fontWeight:700, marginBottom:8 }}>Model Accuracy Summary</div>
                  <div className="grid-4">
                    {['gbr','lstm','arima','combined'].map(k => {
                      const fromComparison = latestComparison ? latestComparison[`${k}_accuracy`] : null;
                      const fromStatus = mlOverall?.[k]?.accuracy;
                      const fromStatusR2 = mlOverall?.[k]?.r2;
                      const accuracy = fromComparison ?? fromStatus ?? fromStatusR2;
                      return (
                        <StatBox key={k} label={k.toUpperCase() + (fromComparison == null && fromStatus == null ? ' R²' : ' Accuracy')} value={formatPercent(accuracy)} />
                      );
                    })}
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
                    <StatBox label="Avg Overload" value={react?.avg_overload?.toFixed(2)+'%'} color="var(--red)" />
                    <StatBox label="Avg CPU"      value={react?.avg_cpu?.toFixed(2)+'%'} />
                    <StatBox label="Avg Memory"   value={react?.avg_memory?.toFixed(2)+'%'} />
                    <StatBox label="Avg Network"  value={react?.avg_network?.toFixed(2)+'%'} />
                    <StatBox label="Avg Capacity" value={react?.avg_capacity?.toFixed(2)} />
                  </div>
                </div>
                <div>
                  <div style={{ fontWeight:700, color:'var(--text-secondary)', fontSize:13, marginBottom:8 }}>
                    Predictive (Proposed)
                  </div>
                  <div className="grid-3">
                    <StatBox label="Runs"         value={pred?.total_runs} />
                    <StatBox label="Avg Overload" value={pred?.avg_overload?.toFixed(2)+'%'} color="var(--green)" />
                    <StatBox label="Avg CPU"      value={pred?.avg_cpu?.toFixed(2)+'%'} />
                    <StatBox label="Avg Memory"   value={pred?.avg_memory?.toFixed(2)+'%'} />
                    <StatBox label="Avg Network"  value={pred?.avg_network?.toFixed(2)+'%'} />
                    <StatBox label="Avg Capacity" value={pred?.avg_capacity?.toFixed(2)} />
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
                <table style={{ minWidth: 1250 }}>
                  <thead>
                    <tr>
                      <th>ID</th><th>Type</th><th>Pattern</th><th>Steps</th>
                      <th>Overloads</th><th>Overload%</th><th>Avg CPU</th><th>Avg Memory</th><th>Avg Network</th>
                      <th>Avg Cap</th><th>Cost</th><th>↑ Up</th><th>↓ Down</th><th>Created</th>
                    </tr>
                  </thead>
                  <tbody>
                    {records.map(r => (
                      <tr key={r.id}>
                        <td>#{r.id}</td>
                        <td>
                          <span className={`badge ${r.scheduler_type==='reactive'?'badge-red':'badge-green'}`}>
                            {r.scheduler_type}
                          </span>
                        </td>
                        <td>
                          <span className={`badge ${r.pattern==='spike'?'badge-red':r.pattern==='gradual'?'badge-green':r.pattern==='periodic'?'badge-yellow':'badge-purple'}`}>
                            {r.pattern}
                          </span>
                        </td>
                        <td>{r.steps}</td>
                        <td style={{color: r.overload_events>0?'var(--red)':'var(--green)', fontWeight:600}}>
                          {r.overload_events}
                        </td>
                        <td>{r.overload_rate?.toFixed(1)}%</td>
                        <td>{r.avg_cpu?.toFixed(1)}%</td>
                        <td>{r.avg_memory?.toFixed(1)}%</td>
                        <td>{r.avg_network?.toFixed(1)}%</td>
                        <td>{r.avg_capacity?.toFixed(1)}</td>
                        <td>{r.total_cost?.toFixed(0)}</td>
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
