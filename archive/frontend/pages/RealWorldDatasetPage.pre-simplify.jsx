// src/pages/RealWorldDatasetPage.jsx
import { useState, useEffect, useRef, useCallback } from 'react';
import toast from 'react-hot-toast';
import { simulationAPI } from '../services/api';
import WorkloadChart from '../charts/WorkloadChart';
import { StatBox } from '../components/ui';

const PATTERNS = ['bitbrains_trace'];

const PATTERN_DESCRIPTIONS = {
  bitbrains_trace: 'Real-world cloud datacenter traces from Bitbrains GWA-T-12 (fastStorage track). The archive has 1,250 production VMs sampled every 5 minutes; models train on VM 193 and are tested on 30 more.',
};

const PATTERN_LABELS = {
  bitbrains_trace: 'Bitbrains GWA-T-12 Cloud Trace',
};

export default function RealWorldDatasetPage() {
  const [form,    setForm]    = useState({ pattern: 'bitbrains_trace', steps: 300, seed: 0, label: '' });
  const [runs,    setRuns]    = useState([]);
  const [loading, setLoading] = useState(false);
  const [selected,setSelected]= useState(null);

  // Live mode state
  const [liveMode, setLiveMode]           = useState(false);
  const [displayedSteps, setDisplayedSteps] = useState([]);
  const intervalRef = useRef(null);

  const [previewData, setPreviewData] = useState(null);
  const [info, setInfo] = useState(null);

  useEffect(() => { simulationAPI.datasetInfo().then(r => setInfo(r.data)).catch(() => {}); }, []);

  const fetchRuns = useCallback(() => (
    simulationAPI.listRuns().then(r => setRuns(r.data)).catch(console.error)
  ), []);

  useEffect(() => { fetchRuns(); }, [fetchRuns]);

  // Fetch preview when pattern changes to a trace
  useEffect(() => {
    setPreviewData(null);
    setLoading(true);
    simulationAPI.previewTrace(form.pattern, form.steps, form.seed)
      .then(res => setPreviewData({ pattern: form.pattern, datapoints: res.data }))
      .catch(() => toast.error('Failed to load trace preview'))
      .finally(() => setLoading(false));
  }, [form.pattern, form.steps, form.seed]);

  const handleGenerate = async () => {
    setLoading(true);
    try {
      const res = await simulationAPI.generate(form);
      toast.success(`Saved ${res.data.steps} steps`);
      setSelected(res.data);
      setDisplayedSteps([]);
      fetchRuns();
    } catch (e) {
      toast.error(e.response?.data?.error || 'Saving failed');
    } finally {
      setLoading(false);
    }
  };

  const handleSelectRun = async (id) => {
    try {
      const res = await simulationAPI.getRun(id);
      setSelected(res.data);
      setPreviewData(null); // Clear preview when selecting a run
      setDisplayedSteps([]);
    } catch { toast.error('Failed to load run'); }
  };

  const handleDelete = async (id, e) => {
    e.stopPropagation();
    try {
      await simulationAPI.deleteRun(id);
      toast.success('Run deleted');
      if (selected?.id === id) setSelected(null);
      fetchRuns();
    } catch { toast.error('Delete failed'); }
  };

  /* ── Live Mode: reveal data points one by one ─────────────────────────── */
  useEffect(() => {
    // Clear any existing interval
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }

    if (!liveMode || !selected?.datapoints?.length) {
      return;
    }

    setDisplayedSteps([]);
    let i = 0;
    intervalRef.current = setInterval(() => {
      if (i >= selected.datapoints.length) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
        return;
      }
      setDisplayedSteps(prev => [...prev, selected.datapoints[i]]);
      i++;
    }, 80);

    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    };
  }, [liveMode, selected]);

  /* ── Chart data: live mode shows progressive reveal, normal shows all ── */
  const chartData = previewData ? previewData.datapoints : (liveMode && displayedSteps.length > 0
    ? displayedSteps
    : selected?.datapoints);
    

  return (
    <div>
      <div className="page-header">
        <div className="page-title">Real-World Datasets</div>
        <div className="page-subtitle">
          Browse the normalised four-resource Bitbrains GWA-T-12 trace and save slices for inspection.
        </div>
      </div>

      {info && (
        <div className="card">
          <div className="section-title">Chronological split of the training VM ({info.n_steps} steps × {info.step_minutes} min)</div>
          <div className="grid-4">
            <StatBox label="Train (fit models)" value={`${info.split.train.days} days`} sub={`steps ${info.split.train.start}–${info.split.train.end}`} />
            <StatBox label="Validation (tune, select)" value={`${info.split.val.days} days`} sub={`steps ${info.split.val.start}–${info.split.val.end}`} />
            <StatBox label="Test (report)" value={`${info.split.test.days} days`} sub={`steps ${info.split.test.start}–${info.split.test.end}`} />
            <StatBox label="Unseen evaluation VMs" value={info.evaluation_vms?.vms?.length ?? 0} sub="test periods used in Results" />
          </div>
        </div>
      )}

      <div className="grid-2" style={{ marginBottom: 24 }}>
        {/* Control Panel */}
        <div className="card">
          <div className="section-title">Browse the trace</div>

          <div className="form-group">
            <label className="form-label">Pattern Type</label>
            <select className="form-control"
              value={form.pattern}
              onChange={e => setForm(f => ({...f, pattern: e.target.value}))}>
              {PATTERNS.map(p => <option key={p} value={p}>{PATTERN_LABELS[p] || p}</option>)}
            </select>
            <div style={{ marginTop: 8, padding: '8px 12px', background:'var(--bg-input)',
                          borderRadius: 'var(--radius-sm)', fontSize: 12, color:'var(--text-muted)' }}>
              {PATTERN_DESCRIPTIONS[form.pattern]}
            </div>
          </div>

          <div className="form-group">
            <label className="form-label">Steps (5 min each; up to 1,000 can be saved)</label>
            <input type="number" className="form-control"
              min={50} max={1000} value={form.steps}
              onChange={e => setForm(f => ({...f, steps: +e.target.value}))} />
          </div>

          <div className="form-group">
            <label className="form-label">Start offset (steps from the start of the trace)</label>
            <input type="number" className="form-control"
              min={0} max={99999} value={form.seed}
              onChange={e => setForm(f => ({...f, seed: +e.target.value}))} />
          </div>

          <div className="form-group">
            <label className="form-label">Label (optional)</label>
            <input type="text" className="form-control"
              placeholder="e.g. Flash sale test"
              value={form.label}
              onChange={e => setForm(f => ({...f, label: e.target.value}))} />
          </div>

          <button className="btn btn-primary btn-lg" style={{width:'100%'}}
            onClick={handleGenerate} disabled={loading}>
            {loading ? <><span className="loading-spinner"/>&nbsp;Saving…</> : 'Save slice to database'}
          </button>

          {/* Live Mode toggle */}
          {selected?.datapoints && !previewData && (
            <div style={{ marginTop: 16, display: 'flex', alignItems: 'center', gap: 10,
                          padding: '10px 14px', background: 'var(--bg-input)',
                          borderRadius: 'var(--radius-md)', border: '1px solid var(--border)' }}>
              <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer',
                              fontSize: 13, fontWeight: 600, color: liveMode ? 'var(--green)' : 'var(--text-muted)' }}>
                <input type="checkbox" checked={liveMode}
                  onChange={e => setLiveMode(e.target.checked)}
                  style={{ accentColor: 'var(--green)', width: 16, height: 16 }} />
                Live Mode
              </label>
              <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                {liveMode
                  ? `${displayedSteps.length} / ${selected.datapoints.length} steps`
                  : 'Toggle to animate data reveal'}
              </span>
              {liveMode && displayedSteps.length > 0 && displayedSteps.length < selected.datapoints.length && (
                <span className="pulse-dot" />
              )}
            </div>
          )}
        </div>

        {/* Pattern preview */}
        <div className="card">
          <div className="section-title">
            {previewData ? `Full Trace Preview (Downsampled)` : `Pattern Preview — ${form.pattern}`}
          </div>
          {chartData ? (
            <WorkloadChart records={chartData} title={previewData ? `${PATTERN_LABELS[previewData.pattern]} Overview` : `${selected.pattern} | ${selected.steps} steps`} />
          ) : (
            <div className="empty-state">
              <span className="empty-state-icon">—</span>
              <span>Choose a slice or select a saved run to preview</span>
            </div>
          )}
          {selected && !previewData && (
            <div style={{ marginTop: 16, display:'flex', gap:8, flexWrap:'wrap' }}>
              {[
                ['Pattern',  selected.pattern],
                ['Steps',    selected.steps],
                ['Start offset', selected.seed],
                ['ID',       `#${selected.id}`],
                ['Resources', 'CPU · Memory · Network · Disk'],
              ].map(([k,v]) => (
                <span key={k} className="badge badge-blue">{k}: {v}</span>
              ))}
            </div>
          )}
          {previewData && (
            <div style={{ marginTop: 16, fontSize: 13, color: 'var(--text-muted)' }}>
              Choose a <strong>start offset</strong> and <strong>number of steps</strong> on the left, then click <strong>Save slice to database</strong> to keep it.
            </div>
          )}
        </div>
      </div>

      {/* Run history */}
      <div className="card">
        <div className="section-title" style={{ display:'flex', justifyContent:'space-between' }}>
          <span>Workload Run History</span>
          <span className="badge badge-blue">{runs.length} runs</span>
        </div>
        {runs.length === 0 ? (
          <div className="empty-state">
            <span className="empty-state-icon">—</span>
            <span>No runs yet — generate a workload above.</span>
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>ID</th><th>Pattern</th><th>Steps</th><th>Seed</th><th>Label</th><th>Created</th><th></th>
                </tr>
              </thead>
              <tbody>
                {runs.map(r => (
                  <tr key={r.id} onClick={() => handleSelectRun(r.id)}
                    style={{ cursor:'pointer', background: selected?.id===r.id ? 'var(--bg-card-hover)' : '' }}>
                    <td><span className="badge badge-blue">#{r.id}</span></td>
                    <td><span className="badge badge-purple">{r.pattern}</span></td>
                    <td>{r.steps}</td>
                    <td>{r.seed}</td>
                    <td style={{ color:'var(--text-muted)', fontStyle: r.label?'':'italic' }}>
                      {r.label || '—'}
                    </td>
                    <td>{new Date(r.created_at).toLocaleString()}</td>
                    <td>
                      <button className="btn btn-danger btn-sm"
                        onClick={e => handleDelete(r.id, e)}>Delete</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
