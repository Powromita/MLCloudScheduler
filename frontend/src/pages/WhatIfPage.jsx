// src/pages/WhatIfPage.jsx — What-if Simulator: give the models a workload, compare schedulers
import { useEffect, useMemo, useState } from 'react';
import toast from 'react-hot-toast';
import { getApiErrorMessage, mlAPI, schedulerAPI } from '../services/api';
import { InputPreviewChart, ResourceCapacityCharts } from '../charts/ResourceCapacityCharts';
import { ALL_MODELS, MODEL_META, RESOURCES, deltaClass, fmt } from '../constants/modelConfig';
import { DEFAULT_LEVELS, HISTORY_STEPS, SCENARIOS, generateScenario, parseValues } from '../constants/scenarios';
import { Callout, PageHeader, StatBox } from '../components/ui';

const EXAMPLE_TEXT = {
  cpu: '30 31 30 32 31 30 33 45 62 78 80 79 81 78 60 45 33 31 30 31 30 32 31 30',
  memory: '40 40 41 40 41 42 44 50 58 63 64 64 65 63 58 50 44 42 41 40 40 41 40 40',
  network: '20 22 21 20 23 22 25 48 75 88 90 87 89 85 70 45 26 22 21 20 22 21 20 21',
  disk: '10 11 10 12 11 10 13 22 33 41 44 43 45 42 33 22 13 11 10 11 10 12 11 10',
};

export default function WhatIfPage() {
  const [mode, setMode] = useState('real');               // 'real' | 'scenario' | 'custom'
  const [real, setReal] = useState({ vm: '890', offset: 288, steps: 144 });
  const [realData, setRealData] = useState(null);
  const [kind, setKind] = useState('bursts');
  const [steps, setSteps] = useState(144);
  const [noise, setNoise] = useState(2);
  const [seed, setSeed] = useState(1);
  const [levels, setLevels] = useState(DEFAULT_LEVELS);
  const [text, setText] = useState(EXAMPLE_TEXT);
  const [settings, setSettings] = useState({ model_type: '', target_util: 0.7, delay_minutes: 15,
                                             use_margin: true, include_oracle: true });
  const [proposed, setProposed] = useState('lstm');
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (mode !== 'real') return;
    const id = setTimeout(() => {
      schedulerAPI.realSlice(real).then(r => setRealData(r.data))
        .catch(e => toast.error(getApiErrorMessage(e, 'Could not load the VM trace')));
    }, 250);
    return () => clearTimeout(id);
  }, [mode, real]);

  useEffect(() => {
    mlAPI.status().then(r => setProposed(r.data?.meta?.selected_model || 'lstm')).catch(() => {});
  }, []);

  const scenario = useMemo(() => generateScenario(kind, { steps, levels, noise, seed }),
                           [kind, steps, levels, noise, seed]);
  const custom = useMemo(() => Object.fromEntries(RESOURCES.map(r => [r.key, parseValues(text[r.key])])), [text]);
  const customLen = Math.max(...RESOURCES.map(r => custom[r.key].length));
  const series = mode === 'scenario' ? scenario : mode === 'custom' ? custom : realData?.demand;
  const warmup = mode === 'scenario' ? HISTORY_STEPS : mode === 'real' ? (realData?.warmup ?? 0) : 0;

  const setLevel = (res, field, value) =>
    setLevels(l => ({ ...l, [res]: { ...l[res], [field]: Math.min(100, Math.max(0, +value)) } }));
  const set = (k, v) => setSettings(s => ({ ...s, [k]: v }));

  const run = async () => {
    if (mode === 'real' && !realData) return;
    if (mode === 'custom' && customLen < 12) {
      toast.error('Enter at least 12 values (one hour) for one resource.');
      return;
    }
    setRunning(true);
    try {
      const demand = Object.fromEntries(RESOURCES.map(r => [r.key, series[r.key]]).filter(([, v]) => v.length));
      const res = await schedulerAPI.whatIf({
        ...settings, model_type: settings.model_type || null, demand,
        warmup,
      });
      setResult(res.data);
      toast.success('Simulation complete');
    } catch (e) {
      toast.error(getApiErrorMessage(e, 'Simulation failed'));
    }
    setRunning(false);
  };

  const s = result?.schedulers;
  const runs = s ? [
    { key: 'reactive', label: 'Reactive', capacity: s.reactive.capacity },
    { key: 'predictive', label: 'Predictive', capacity: s.predictive.capacity },
    ...(s.oracle ? [{ key: 'oracle', label: 'Oracle', capacity: s.oracle.capacity }] : []),
  ] : [];
  const modelLabel = MODEL_META[result?.model]?.label ?? result?.model;
  const slow = ['gbr', 'arima', 'combined'].includes(settings.model_type);

  return (
    <div>
      <PageHeader title="What-if Simulator"
        subtitle="Give the models a workload for CPU, memory, network and disk, and see how the predictive scheduler compares with reactive scaling." />

      <Callout>
        The predictive scheduler calls the trained model live at every 5-minute step. It uses the same
        simulator, sizing rule and start-up delay as the Results page; only the workload is yours. Each
        capacity unit serves 10 points of <strong>every</strong> resource, so capacity is the same line on all four charts.
      </Callout>

      <div className="card">
        <div className="section-title" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span>1. Workload</span>
          <span style={{ display: 'flex', gap: 6 }}>
            <button className={`chip ${mode === 'real' ? 'active' : ''}`} onClick={() => setMode('real')}>Real Bitbrains VM</button>
            <button className={`chip ${mode === 'scenario' ? 'active' : ''}`} onClick={() => setMode('scenario')}>Scenario</button>
            <button className={`chip ${mode === 'custom' ? 'active' : ''}`} onClick={() => setMode('custom')}>Enter my own values</button>
          </span>
        </div>

        {mode === 'real' ? (
          <>
            <div className="text-muted" style={{ fontSize: 12, marginBottom: 12 }}>
              Real CPU, memory, network and disk from the <strong>held-out test period</strong> (the last 20% in
              time) of the VMs the paper reports on. VM 193 was used in training (its earlier part); the other 30
              VMs were <strong>never seen</strong> by any model.
            </div>
            <div style={{ display: 'flex', gap: 16, alignItems: 'end', flexWrap: 'wrap' }}>
              <div className="form-group" style={{ marginBottom: 0, width: 230 }}>
                <label className="form-label">VM</label>
                <select className="form-control" value={real.vm} onChange={e => setReal(r => ({ ...r, vm: e.target.value, offset: 0 }))}>
                  {(realData?.vms || ['primary', real.vm]).filter((v, i, a) => a.indexOf(v) === i).map(v => (
                    <option key={v} value={v}>{v === 'primary' ? 'VM 193 (seen in training)' : `VM ${v} (unseen)`}</option>
                  ))}
                </select>
              </div>
              <div className="form-group" style={{ marginBottom: 0, width: 220 }}>
                <label className="form-label">Start (step in test period, 0–{(realData?.test_steps ?? 1000) - real.steps})</label>
                <input className="form-control" type="number" min={0} max={(realData?.test_steps ?? 1000) - real.steps} step={12}
                       value={real.offset} onChange={e => setReal(r => ({ ...r, offset: Math.max(0, +e.target.value) }))} />
              </div>
              <div className="form-group" style={{ marginBottom: 0, width: 170 }}>
                <label className="form-label">Length (steps of 5 min)</label>
                <input className="form-control" type="number" min={24} max={288} value={real.steps}
                       onChange={e => setReal(r => ({ ...r, steps: Math.min(288, Math.max(24, +e.target.value)) }))} />
              </div>
              {realData && <span className="text-muted" style={{ fontSize: 12 }}>
                {real.steps} steps = {(real.steps * 5 / 60).toFixed(1)} h, plus {realData.warmup} steps of history
              </span>}
            </div>
          </>
        ) : mode === 'scenario' ? (
          <>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 8 }}>
              {Object.entries(SCENARIOS).map(([k, v]) => (
                <button key={k} className={`chip ${kind === k ? 'active' : ''}`} onClick={() => setKind(k)}>{v.label}</button>
              ))}
            </div>
            <div className="text-muted" style={{ fontSize: 12, marginBottom: 14 }}>{SCENARIOS[kind].desc}</div>

            <div className="grid-4" style={{ marginBottom: 14 }}>
              {RESOURCES.map(({ key, label }) => (
                <div key={key} className="stat-box" style={{ minWidth: 0 }}>
                  <div className="stat-label">{label}</div>
                  {['base', 'peak'].map(field => (
                    <div key={field} style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 8 }}>
                      <span style={{ width: 34, fontSize: 12, color: 'var(--text-secondary)' }}>{field}</span>
                      <input type="range" min={0} max={100} value={levels[key][field]} style={{ flex: 1, minWidth: 0, width: '100%' }}
                             onChange={e => setLevel(key, field, e.target.value)} />
                      <input className="form-control" type="number" min={0} max={100} value={levels[key][field]}
                             style={{ width: 58, flexShrink: 0, padding: '4px 6px' }} onChange={e => setLevel(key, field, e.target.value)} />
                    </div>
                  ))}
                </div>
              ))}
            </div>

            <div style={{ display: 'flex', gap: 16, alignItems: 'end', flexWrap: 'wrap' }}>
              <div className="form-group" style={{ marginBottom: 0, width: 160 }}>
                <label className="form-label">Length (steps of 5 min)</label>
                <input className="form-control" type="number" min={24} max={288} value={steps}
                       onChange={e => setSteps(Math.min(288, Math.max(24, +e.target.value)))} />
              </div>
              <div className="form-group" style={{ marginBottom: 0, width: 130 }}>
                <label className="form-label">Noise (points)</label>
                <input className="form-control" type="number" min={0} max={15} step={0.5} value={noise}
                       onChange={e => setNoise(Math.min(15, Math.max(0, +e.target.value)))} />
              </div>
              <div className="form-group" style={{ marginBottom: 0, width: 110 }}>
                <label className="form-label">Random seed</label>
                <input className="form-control" type="number" min={1} value={seed} onChange={e => setSeed(+e.target.value || 1)} />
              </div>
              <button className="btn btn-outline btn-sm" onClick={() => setLevels(DEFAULT_LEVELS)}>Reset levels</button>
            </div>
          </>
        ) : (
          <>
            <div className="text-muted" style={{ fontSize: 12, marginBottom: 10 }}>
              One value per 5-minute step, 0–100, separated by spaces or commas. Shorter series repeat their last
              value. All values are simulated; the first value is repeated as history before them.
            </div>
            <div className="grid-2" style={{ marginBottom: 6 }}>
              {RESOURCES.map(({ key, label }) => (
                <div key={key} className="form-group" style={{ marginBottom: 0 }}>
                  <label className="form-label">{label} ({custom[key].length} values)</label>
                  <textarea className="form-control" rows={3} value={text[key]}
                            style={{ fontFamily: 'monospace', fontSize: 12 }}
                            onChange={e => setText(t => ({ ...t, [key]: e.target.value }))} />
                </div>
              ))}
            </div>
          </>
        )}

        <div style={{ marginTop: 16 }}>
          <InputPreviewChart series={series} historySteps={warmup} />
        </div>
      </div>

      <div className="card">
        <div className="section-title">2. Schedulers</div>
        <div style={{ display: 'flex', gap: 16, alignItems: 'end', flexWrap: 'wrap' }}>
          <div className="form-group" style={{ marginBottom: 0, width: 270 }}>
            <label className="form-label">Forecast model</label>
            <select className="form-control" value={settings.model_type} onChange={e => set('model_type', e.target.value)}>
              <option value="">Proposed model ({MODEL_META[proposed]?.label})</option>
              {ALL_MODELS.map(m => <option key={m} value={m}>{MODEL_META[m].label}</option>)}
            </select>
          </div>
          <div className="form-group" style={{ marginBottom: 0, width: 150 }}>
            <label className="form-label">Target utilisation</label>
            <select className="form-control" value={settings.target_util} onChange={e => set('target_util', +e.target.value)}>
              {[0.5, 0.6, 0.7, 0.8, 0.9].map(t => <option key={t} value={t}>{Math.round(t * 100)}%</option>)}
            </select>
          </div>
          <div className="form-group" style={{ marginBottom: 0, width: 160 }}>
            <label className="form-label">Capacity start-up delay</label>
            <select className="form-control" value={settings.delay_minutes} onChange={e => set('delay_minutes', +e.target.value)}>
              <option value={5}>5 minutes</option>
              <option value={15}>15 minutes</option>
            </select>
          </div>
          <label style={{ display: 'flex', gap: 6, alignItems: 'center', fontSize: 13, color: 'var(--text-secondary)' }}>
            <input type="checkbox" checked={settings.use_margin} onChange={e => set('use_margin', e.target.checked)} />
            adaptive margin
          </label>
          <label style={{ display: 'flex', gap: 6, alignItems: 'center', fontSize: 13, color: 'var(--text-secondary)' }}>
            <input type="checkbox" checked={settings.include_oracle} onChange={e => set('include_oracle', e.target.checked)} />
            include oracle
          </label>
          <button className="btn btn-primary" disabled={running} onClick={run}>
            {running ? 'Running the models…' : 'Run simulation'}
          </button>
        </div>
        {slow && <div className="text-muted" style={{ fontSize: 12, marginTop: 8 }}>
          This model is slower per forecast (GBR ≈ 86 ms, ARIMA ≈ 18 ms), so a long workload can take up to a minute.
        </div>}
      </div>

      {s && (
        <>
          <div className="card">
            <div className="section-title">
              Results: {result.steps} steps · target {Math.round(result.target_util * 100)}% ·
              start-up delay {result.delay_minutes} min · predictive uses {modelLabel}{result.use_margin ? ' + adaptive margin' : ''}
            </div>
            <div className="grid-3" style={{ marginBottom: 16 }}>
              <StatBox label="Unmet demand: reactive" value={`${fmt(s.reactive.unmet_rate)}%`}
                       sub={`${s.reactive.unmet_steps} steps · avg ${fmt(s.reactive.avg_capacity)} units`} color={'#e05d5d'} />
              <StatBox label="Unmet demand: predictive" value={`${fmt(s.predictive.unmet_rate)}%`}
                       sub={`${s.predictive.unmet_steps} steps · avg ${fmt(s.predictive.avg_capacity)} units`} color={'#3fbf7f'} />
              {s.oracle
                ? <StatBox label="Unmet demand: oracle (perfect forecast)" value={`${fmt(s.oracle.unmet_rate)}%`}
                           sub={`${s.oracle.unmet_steps} steps · avg ${fmt(s.oracle.avg_capacity)} units`} />
                : <div />}
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>Metric</th><th>Reactive (baseline)</th><th>Predictive (proposed)</th>{s.oracle && <th>Oracle (bound)</th>}</tr>
                </thead>
                <tbody>
                  <tr>
                    <td style={{ fontWeight: 600 }}>Unmet demand (% of steps)</td>
                    <td className="metric-value">{fmt(s.reactive.unmet_rate)}%</td>
                    <td className={`metric-value ${deltaClass(s.predictive.unmet_rate, s.reactive.unmet_rate)}`}>{fmt(s.predictive.unmet_rate)}%</td>
                    {s.oracle && <td className="metric-value text-muted">{fmt(s.oracle.unmet_rate)}%</td>}
                  </tr>
                  {RESOURCES.map(({ key, label }) => (
                    <tr key={key}>
                      <td>Unmet steps: {label}</td>
                      <td className="metric-value">{s.reactive.unmet_by_resource[key]}</td>
                      <td className={`metric-value ${deltaClass(s.predictive.unmet_by_resource[key], s.reactive.unmet_by_resource[key])}`}>
                        {s.predictive.unmet_by_resource[key]}
                      </td>
                      {s.oracle && <td className="metric-value text-muted">{s.oracle.unmet_by_resource[key]}</td>}
                    </tr>
                  ))}
                  <tr>
                    <td style={{ fontWeight: 600 }}>Average capacity (units): cost</td>
                    <td className="metric-value">{fmt(s.reactive.avg_capacity)}</td>
                    <td className={`metric-value ${deltaClass(s.predictive.avg_capacity, s.reactive.avg_capacity)}`}>{fmt(s.predictive.avg_capacity)}</td>
                    {s.oracle && <td className="metric-value text-muted">{fmt(s.oracle.avg_capacity)}</td>}
                  </tr>
                  <tr>
                    <td>Scale-up actions</td>
                    <td className="metric-value">{s.reactive.scale_ups}</td>
                    <td className="metric-value">{s.predictive.scale_ups}</td>
                    {s.oracle && <td className="metric-value text-muted">{s.oracle.scale_ups}</td>}
                  </tr>
                </tbody>
              </table>
            </div>
            <div className="text-muted" style={{ fontSize: 12, marginTop: 10 }}>
              Lower unmet demand at higher capacity is a trade-off, not a free win.
            </div>
          </div>

          <div className="card">
            <div className="section-title">Forecast accuracy on this workload (5 minutes ahead)</div>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Forecast</th>{RESOURCES.map(r => <th key={r.key}>{r.label} MAE</th>)}<th>Average</th></tr></thead>
                <tbody>
                  {[[modelLabel, result.forecast_mae], ['Persistence (last value)', result.persistence_mae]].map(([label, m]) => {
                    const avg = RESOURCES.reduce((a, r) => a + m[r.key], 0) / RESOURCES.length;
                    const pAvg = RESOURCES.reduce((a, r) => a + result.persistence_mae[r.key], 0) / RESOURCES.length;
                    return (
                      <tr key={label}>
                        <td style={{ fontWeight: 600 }}>{label}</td>
                        {RESOURCES.map(r => <td key={r.key} className="metric-value">{fmt(m[r.key])}</td>)}
                        <td className={`metric-value ${m === result.forecast_mae ? deltaClass(avg, pAvg) : ''}`}>{fmt(avg)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="text-muted" style={{ fontSize: 12, marginTop: 10 }}>
              Error in points on the 0–100 scale. One slice is an illustration; the paper's numbers are averaged over 31 VMs
              (Results page). On real data, persistence is a strong baseline at 5 minutes.
            </div>
          </div>

          <div className="card">
            <div className="section-title">Demand, forecast and capacity per resource</div>
            <div className="text-muted" style={{ fontSize: 12, marginBottom: 12 }}>
              White: demand. Dashed purple: the model's forecast made 5 minutes earlier. Red ✕ / green ● mark
              steps where the reactive / predictive scheduler had less capacity than demand.
            </div>
            <ResourceCapacityCharts demand={result.demand} forecast={result.forecast} runs={runs}
                                    forecastLabel={`${modelLabel} forecast (5 min ahead)`} />
          </div>
        </>
      )}
    </div>
  );
}
