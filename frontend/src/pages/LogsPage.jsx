// src/pages/LogsPage.jsx
import { useEffect, useState } from 'react';
import { schedulerAPI, evaluationAPI, mlAPI } from '../services/api';
import { ALL_MODELS, MODEL_META, fmt } from '../constants/modelConfig';

const typeColor = (t) => (t === 'reactive' ? 'var(--red)' : t === 'oracle' ? 'var(--text-secondary)' : 'var(--green)');

const ACTION_COLOR = {
  scale_up:   'var(--green)',
  scale_down: 'var(--yellow)',
  hold:       'var(--text-muted)',
};

export default function LogsPage() {
  const [runs,     setRuns]     = useState([]);
  const [evals,    setEvals]    = useState([]);
  const [models,   setModels]   = useState([]);
  const [selected, setSelected] = useState(null);
  const [detail,   setDetail]   = useState(null);
  const [loading,  setLoading]  = useState(true);
  const [tab,      setTab]      = useState('runs');

  useEffect(() => {
    Promise.all([
      schedulerAPI.listRuns(),
      evaluationAPI.list(),
      mlAPI.comparisonList(),
    ]).then(([r, e, m]) => {
      setRuns(r.data);
      setEvals(e.data);
      setModels(m.data || []);
    }).catch(console.error)
      .finally(() => setLoading(false));
  }, []);

  const handleSelectRun = (run) => {
    setSelected(run);
    schedulerAPI.getRun(run.id).then(r => setDetail(r.data)).catch(console.error);
  };

  return (
    <div>
      <div className="page-header">
        <div className="page-title">Run Logs</div>
        <div className="page-subtitle">Every scheduler run, paired evaluation and model comparison made from this dashboard, with step-by-step actions.</div>
      </div>

      <div className="tabs">
        <button className={`tab-btn ${tab==='runs' ?'active':''}`} onClick={()=>setTab('runs')}>Scheduler Runs</button>
        <button className={`tab-btn ${tab==='evals'?'active':''}`} onClick={()=>setTab('evals')}>Evaluation Results</button>
        <button className={`tab-btn ${tab==='models'?'active':''}`} onClick={()=>setTab('models')}>Model Evaluations</button>
      </div>

      {loading ? <div className="empty-state"><span className="loading-spinner"/></div> : (
        <>
          {/* Scheduler Runs tab */}
          {tab === 'runs' && (
            <div className="grid-2">
              <div className="card" style={{ maxHeight:600, overflow:'auto' }}>
                <div className="section-title" style={{display:'flex',justifyContent:'space-between'}}>
                  <span>All Runs</span>
                  <span className="badge badge-blue">{runs.length}</span>
                </div>
                {runs.length===0 ? (
                  <div className="empty-state">
                    <span className="empty-state-icon">—</span>
                    <span>No runs yet.</span>
                  </div>
                ) : runs.map(r => (
                  <div key={r.id}
                    onClick={() => handleSelectRun(r)}
                    style={{
                      padding:'10px 14px',
                      borderRadius:'var(--radius-md)',
                      cursor:'pointer',
                      marginBottom:4,
                      background: selected?.id===r.id ? 'var(--bg-card-hover)' : 'var(--bg-input)',
                      border:`1px solid ${selected?.id===r.id ? 'var(--border-strong)' : 'var(--border-subtle)'}`,
                      transition:'all 0.15s',
                    }}>
                    <div style={{display:'flex', justifyContent:'space-between', marginBottom:4}}>
                      <span style={{fontWeight:600, fontSize:13}}>
                        #{r.id} — <span style={{ color: typeColor(r.scheduler_type) }}>{r.scheduler_type}</span>
                        {r.forecast_model && <span className="text-muted"> · {MODEL_META[r.forecast_model]?.label ?? r.forecast_model}{r.use_margin ? ' + margin' : ''}</span>}
                      </span>
                      <span className="badge badge-blue">target {Math.round((r.target_util ?? 0.7) * 100)}%</span>
                    </div>
                    <div style={{fontSize:12, color:'var(--text-muted)', display:'flex', gap:12}}>
                      <span>{fmt(r.sla_violation_rate)}% unmet</span>
                      <span>{fmt(r.overload_rate, 1)}% overload</span>
                      <span>{fmt(r.avg_cpu, 1)}% cpu</span>
                      <span>{fmt(r.avg_capacity, 1)} units</span>
                    </div>
                  </div>
                ))}
              </div>

              {/* Detail panel */}
              <div className="card" style={{ maxHeight:600, overflow:'auto' }}>
                <div className="section-title">Step-by-Step Actions</div>
                {!detail ? (
                  <div className="empty-state">
                    <span className="empty-state-icon">—</span>
                    <span>Select a run to see actions</span>
                  </div>
                ) : (
                  <>
                    <div style={{display:'flex', gap:8, marginBottom:12, flexWrap:'wrap'}}>
                      <span className={`badge ${detail.scheduler_type==='reactive'?'badge-red':'badge-green'}`}>
                        {detail.scheduler_type}
                      </span>
                      <span className="badge badge-blue">test offset {detail.seed} · {detail.steps} steps</span>
                      <span className="badge badge-blue">{detail.sla_violations} unmet steps</span>
                    </div>
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr><th>t</th><th>CPU demand</th><th>Units</th><th>CPU util</th><th>Action</th><th>Trigger</th><th>OL</th></tr>
                        </thead>
                        <tbody>
                          {(detail.actions || []).slice(0,200).map(a => (
                            <tr key={a.time_step}>
                              <td style={{fontSize:11}}>{a.time_step}</td>
                              <td>{a.workload?.toFixed(1)}</td>
                              <td>{a.capacity}</td>
                              <td>{a.cpu_usage?.toFixed(1)}%</td>
                              <td style={{color: ACTION_COLOR[a.action], fontWeight:600, fontSize:11}}>
                                {a.action==='scale_up'?' ↑ UP':a.action==='scale_down'?' ↓ DOWN':' — hold'}
                              </td>
                              <td style={{ fontSize: 11 }} className="text-muted">{a.trigger_resource}</td>
                              <td>{a.overloaded ? <span style={{color:'var(--red)'}}>●</span> : ''}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                      {detail.actions?.length > 200 && (
                        <div style={{fontSize:12, color:'var(--text-muted)', textAlign:'center', padding:8}}>
                          Showing first 200 of {detail.actions.length} steps
                        </div>
                      )}
                    </div>
                  </>
                )}
              </div>
            </div>
          )}

          {/* Evaluation Results tab */}
          {tab === 'evals' && (
            <div className="card">
              <div className="section-title" style={{display:'flex',justifyContent:'space-between'}}>
                <span>Saved Evaluation Results</span>
                <span className="badge badge-blue">{evals.length} evaluations</span>
              </div>
              {evals.length === 0 ? (
                <div className="empty-state">
                  <span className="empty-state-icon">—</span>
                  <span>No evaluations yet — run one in the Scheduler Lab.</span>
                </div>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>ID</th><th>Slice</th><th>Target</th><th>Model</th>
                        <th>Unmet R</th><th>Unmet P</th><th>Units R</th><th>Units P</th>
                        <th>Overload R</th><th>Overload P</th><th>Created</th>
                      </tr>
                    </thead>
                    <tbody>
                      {evals.map(e => (
                        <tr key={e.id}>
                          <td>#{e.id}</td>
                          <td>{e.seed}…{e.seed + e.steps}</td>
                          <td>{Math.round((e.target_util ?? 0.7) * 100)}%</td>
                          <td>{MODEL_META[e.forecast_model]?.label ?? (e.forecast_model || '—')}</td>
                          <td className="metric-value">{fmt(e.r_sla_violation_rate)}%</td>
                          <td className={`metric-value ${e.p_sla_violation_rate < e.r_sla_violation_rate ? 'text-good' : e.p_sla_violation_rate > e.r_sla_violation_rate ? 'text-bad' : ''}`}>{fmt(e.p_sla_violation_rate)}%</td>
                          <td className="metric-value">{fmt(e.r_avg_capacity)}</td>
                          <td className="metric-value">{fmt(e.p_avg_capacity)}</td>
                          <td>{fmt(e.r_overload_rate, 1)}%</td>
                          <td>{fmt(e.p_overload_rate, 1)}%</td>
                          <td style={{fontSize:12}}>{new Date(e.created_at).toLocaleString()}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {tab === 'models' && (
            <div className="card">
              <div className="section-title" style={{display:'flex',justifyContent:'space-between'}}>
                <span>Saved model comparisons (test-period slices)</span>
                <span className="badge badge-blue">{models.length} runs</span>
              </div>
              {models.length === 0 ? (
                <div className="empty-state">
                  <span className="empty-state-icon">—</span>
                  <span>No model comparisons yet — run a model evaluation first.</span>
                </div>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>ID</th><th>Slice</th>{ALL_MODELS.map(m => <th key={m}>{MODEL_META[m].label} MAE</th>)}
                        <th>Lowest</th><th>Created</th>
                      </tr>
                    </thead>
                    <tbody>
                      {models.map(m => (
                        <tr key={m.id}>
                          <td>#{m.id}</td>
                          <td>{m.seed}…{m.seed + m.series_length}</td>
                          {ALL_MODELS.map(k => <td key={k} className="metric-value">{fmt(m.metrics?.[k]?.mae ?? m[`${k}_mae`], 3)}</td>)}
                          <td><span className="badge badge-green">{MODEL_META[m.best_model]?.label ?? m.best_model}</span></td>
                          <td style={{ fontSize: 12 }}>{new Date(m.created_at).toLocaleString()}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
