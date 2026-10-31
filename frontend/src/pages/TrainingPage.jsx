// src/pages/TrainingPage.jsx — train models and see their test-period scores
import { useCallback, useEffect, useState } from 'react';
import toast from 'react-hot-toast';
import { getApiErrorMessage, jobsAPI, mlAPI, runJob } from '../services/api';
import { LEARNED_MODELS, MODEL_META, RESOURCES, fmt, fmtPct } from '../constants/modelConfig';
import { Callout, PageHeader, RoleBadge } from '../components/ui';

const DETAILS = {
  nlinear: 'Linear baseline (NLinear). One linear layer per resource: last 64 steps minus the last value → change over the next 5 steps. Ridge regression on the same multi-VM pool; trains in seconds.',
  gbr: 'ML baseline, trained on the same multi-VM pool. Input: last 20 steps of all four resources (relative to the last value) + last value, mean and std. Target: change over the next 5 steps. 200 trees, depth 3, absolute-error loss.',
  lstm: 'Proposed model. Per-window normalisation (RevIN) → lag/rolling features → Conv1D → 2 × BiLSTM → attention → P50 and P90 heads. Trained on the 51-VM pool; the saved model averages 3 networks trained with different seeds. Pinball loss, early stopping on validation loss.',
  arima: 'Statistical baseline, fitted on VM 193 only. One ARIMA per resource. Order (p,d,q) chosen by AIC on the last 1,500 training steps; parameters then fixed and applied to new history with a Kalman filter.',
  combined: 'Experimental (work in progress). Adaptive ensemble of CNN-BiLSTM and GBR, weighted per resource and horizon by their errors over the last ~19 forecasts (prior weights from validation). Needs both trained first.',
};

export default function TrainingPage() {
  const [status, setStatus] = useState(null);
  const [history, setHistory] = useState([]);
  const [training, setTraining] = useState(null);

  const fetchStatus = useCallback(async () => {
    try {
      const [s, h] = await Promise.all([mlAPI.status(), mlAPI.history()]);
      setStatus(s.data);
      setHistory(h.data || []);
    } catch (e) { console.error(e); }
  }, []);
  useEffect(() => { fetchStatus(); }, [fetchStatus]);

  const [progress, setProgress] = useState('');

  const train = async (mt) => {
    setTraining(mt);
    try {
      const start = () => (mt === 'all' ? mlAPI.trainAll() : mlAPI.train({ model_type: mt }));
      const job = await runJob(start, { onUpdate: j => setProgress(j?.progress || j?.status || '') });
      const recs = job.result?.runs || [];
      const failed = recs.filter(r => r.status !== 'completed');
      if (failed.length) toast.error(`Failed: ${failed.map(f => f.model_type).join(', ')}`);
      else toast.success(mt === 'all' ? 'All models trained' : `${MODEL_META[mt]?.label ?? mt} trained`);
      await fetchStatus();
    } catch (e) { toast.error(`Training failed: ${getApiErrorMessage(e)}`); }
    setTraining(null);
    setProgress('');
  };

  // Re-attach to a training job that is still running (e.g. after a page reload).
  useEffect(() => {
    jobsAPI.list({ status: 'running' }).then(({ data }) => {
      const job = (data || []).find(j => j.kind?.startsWith('train:'));
      if (!job) return;
      setTraining(job.kind.slice(6));
      setProgress(job.progress || 'running');
      runJob(() => Promise.reject({ response: { status: 409, data: { job } } }),
             { onUpdate: j => setProgress(j?.progress || j?.status || '') })
        .then(() => fetchStatus()).catch(() => {}).finally(() => { setTraining(null); setProgress(''); });
    }).catch(() => {});
  }, [fetchStatus]);

  const meta = status?.meta || {};
  const split = meta.split;

  return (
    <div>
      <PageHeader title="Model Training"
        subtitle="Models learn from the training segment only; all scores below are on the held-out test segment of the training VM." />

      <Callout>
        {split ? (
          <>Split of VM 193 ({meta.n_steps} steps): train steps {split.train[0]}–{split.train[1]}, validation{' '}
            {split.val[0]}–{split.val[1]}, test {split.test[0]}–{split.test[1]}. </>
        ) : 'Chronological 70 / 10 / 20 split. '}
        The scheduling model is chosen by {meta.selection_rule || 'validation MAE'}
        {meta.selected_model && <> — currently <strong>{MODEL_META[meta.selected_model]?.label}</strong></>}.
        For the paper results, prefer <code className="mono">make train</code> from the terminal; the button below runs the same pipeline.
      </Callout>

      <div className="card" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 16 }}>
        <div>
          <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 4 }}>Train all models</div>
          <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            NLinear → GBR → CNN-BiLSTM (3 seeds) → ARIMA → adaptive ensemble → anomaly detector, then scoring
            and model selection. Runs in the background (about 1 hour); you can leave this page and come back.
          </div>
          {training && (
            <div className="mono" style={{ fontSize: 12, marginTop: 6, color: 'var(--yellow)' }}>
              <span className="loading-spinner" />&nbsp;{progress || 'starting…'}
            </div>
          )}
        </div>
        <button className="btn btn-primary btn-lg" disabled={!!training} onClick={() => train('all')}>
          {training === 'all' ? 'Training…' : 'Train all'}
        </button>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        {LEARNED_MODELS.map(key => {
          const info = status?.[key];
          const extra = info?.extra_info || {};
          return (
            <div key={key} className="card" style={{ marginBottom: 0 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 16, marginBottom: 14 }}>
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    <span style={{ fontWeight: 700, fontSize: 15, color: MODEL_META[key].color }}>{MODEL_META[key].label}</span>
                    <RoleBadge model={key} />
                    {info?.ready && <span className="badge badge-green">trained</span>}
                    {meta.selected_model === key && <span className="badge badge-blue">used by scheduler</span>}
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 4, maxWidth: 720 }}>{DETAILS[key]}</div>
                </div>
                <button className="btn btn-outline btn-sm" disabled={!!training} onClick={() => train(key)}>
                  {training === key ? 'Training…' : `Retrain ${MODEL_META[key].label}`}
                </button>
              </div>
              {info?.mae != null && (
                <div className="grid-4">
                  <div className="stat-box"><div className="stat-label">MAE (pp)</div><div className="stat-value">{fmt(info.mae, 3)}</div></div>
                  <div className="stat-box"><div className="stat-label">RMSE</div><div className="stat-value">{fmt(info.rmse, 2)}</div></div>
                  <div className="stat-box">
                    <div className="stat-label">Skill vs persistence</div>
                    <div className={`stat-value ${info.skill > 0 ? 'text-good' : 'text-bad'}`}>{fmtPct(info.skill)}</div>
                  </div>
                  <div className="stat-box">
                    <div className="stat-label">MAE by resource</div>
                    <div style={{ fontSize: 12, lineHeight: 1.7 }} className="mono">
                      {RESOURCES.map(r => <div key={r.key}>{r.short} {fmt(extra[`${r.key}_mae`], 2)}</div>)}
                    </div>
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {history.length > 0 && (
        <div className="card" style={{ marginTop: 20 }}>
          <div className="section-title">Training runs from this dashboard</div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>ID</th><th>Model</th><th>Status</th><th>MAE</th><th>RMSE</th><th>CPU R²</th><th>Finished</th></tr></thead>
              <tbody>
                {history.slice(0, 20).map(h => (
                  <tr key={h.id}>
                    <td>#{h.id}</td>
                    <td>{MODEL_META[h.model_type]?.label ?? h.model_type}</td>
                    <td><span className={`badge ${h.status === 'completed' ? 'badge-green' : 'badge-red'}`}>{h.status}</span></td>
                    <td className="metric-value">{fmt(h.mae, 3)}</td>
                    <td className="metric-value">{fmt(h.rmse, 2)}</td>
                    <td className="metric-value">{fmt(h.r2, 3)}</td>
                    <td style={{ fontSize: 12 }}>{h.finished_at ? new Date(h.finished_at).toLocaleString() : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
