// src/pages/RealWorldDatasetPage.jsx — the Bitbrains data: split, trace browser, VM sets
import { useEffect, useState } from 'react';
import toast from 'react-hot-toast';
import { getApiErrorMessage, simulationAPI } from '../services/api';
import WorkloadChart from '../charts/WorkloadChart';
import { fmt } from '../constants/modelConfig';
import { PageHeader, StatBox } from '../components/ui';

function VmTable({ title, note, vms }) {
  if (!vms?.length) return null;
  return (
    <div className="card" style={{ marginBottom: 0 }}>
      <div className="section-title">{title} ({vms.length})</div>
      <div className="text-muted" style={{ fontSize: 12, marginBottom: 10 }}>{note}</div>
      <div className="table-wrap" style={{ maxHeight: 320, overflowY: 'auto' }}>
        <table>
          <thead><tr><th>VM</th><th>Mean CPU</th><th>Source file</th></tr></thead>
          <tbody>
            {[...vms].sort((a, b) => a.mean_cpu - b.mean_cpu).map(vm => (
              <tr key={vm.vm_id}>
                <td className="mono">{vm.vm_id}</td>
                <td className="metric-value">{fmt(vm.mean_cpu, 1)}%</td>
                <td className="mono text-muted" style={{ fontSize: 11 }}>{vm.source}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function RealWorldDatasetPage() {
  const [info, setInfo] = useState(null);
  const [form, setForm] = useState({ steps: 1000, seed: 0 });
  const [records, setRecords] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => { simulationAPI.datasetInfo().then(r => setInfo(r.data)).catch(() => {}); }, []);

  useEffect(() => {
    setLoading(true);
    simulationAPI.previewTrace('bitbrains_trace', form.steps, form.seed)
      .then(r => setRecords(r.data))
      .catch(e => toast.error(getApiErrorMessage(e, 'Failed to load the trace')))
      .finally(() => setLoading(false));
  }, [form.steps, form.seed]);

  const split = info?.split;

  return (
    <div>
      <PageHeader title="Dataset"
        subtitle="Bitbrains GWA-T-12 fastStorage: real business-critical VMs, CPU · memory · network · disk every 5 minutes, scaled to 0–100." />

      {info && (
        <div className="card">
          <div className="section-title">
            Chronological split of the training VM ({info.n_steps} steps × {info.step_minutes} min)
          </div>
          <div className="grid-4">
            <StatBox label="Train (fit models)" value={`${split.train.days} days`} sub={`steps ${split.train.start}–${split.train.end}`} />
            <StatBox label="Validation (tune, select)" value={`${split.val.days} days`} sub={`steps ${split.val.start}–${split.val.end}`} />
            <StatBox label="Test (report)" value={`${split.test.days} days`} sub={`steps ${split.test.start}–${split.test.end}`} />
            <StatBox label="Other VMs"
                     value={`${info.training_vms?.vms?.length ?? 0} + ${info.evaluation_vms?.vms?.length ?? 0}`}
                     sub="training pool + unseen evaluation" />
          </div>
          <div className="text-muted" style={{ fontSize: 12, marginTop: 10 }}>
            Every VM is split the same way. Training-pool VMs contribute only their train and validation
            segments; evaluation VMs are never trained on and only their test segments are reported.
          </div>
        </div>
      )}

      <div className="card">
        <div className="section-title" style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12 }}>
          <span>Training VM 193 — trace browser</span>
          <span style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
            <label className="form-label" style={{ margin: 0 }}>Steps</label>
            <input className="form-control" style={{ width: 100 }} type="number" min={50} max={5000} step={50}
                   value={form.steps} onChange={e => setForm(f => ({ ...f, steps: +e.target.value }))} />
            <label className="form-label" style={{ margin: 0 }}>Start offset</label>
            <input className="form-control" style={{ width: 100 }} type="number" min={0} max={4950} step={50}
                   value={form.seed} onChange={e => setForm(f => ({ ...f, seed: +e.target.value }))} />
          </span>
        </div>
        {loading && !records ? <div className="empty-state"><span className="loading-spinner" /></div> : (
          <WorkloadChart records={records}
                         title={`Steps ${form.seed}–${form.seed + form.steps} (downsampled to ≤ 500 points)`} />
        )}
        {split && (
          <div className="text-muted" style={{ fontSize: 12, marginTop: 8 }}>
            Validation starts at step {split.val.start} and test at step {split.test.start}.
          </div>
        )}
      </div>

      <div className="grid-2">
        <VmTable title="Training-pool VMs" vms={info?.training_vms?.vms}
                 note="Train/validation segments used to fit the CNN-BiLSTM, GBR and ensemble weights." />
        <VmTable title="Evaluation VMs" vms={info?.evaluation_vms?.vms}
                 note="Never trained on. Their test segments are the evidence on the Results page." />
      </div>
    </div>
  );
}
