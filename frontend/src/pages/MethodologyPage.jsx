// src/pages/MethodologyPage.jsx — how the study is designed, and its limits
import { useEffect, useState } from 'react';
import { simulationAPI } from '../services/api';
import { PageHeader, StatBox } from '../components/ui';
import { fmt } from '../constants/modelConfig';

function Section({ n, title, children }) {
  return (
    <div className="card">
      <div className="section-title"><span className="text-muted mono" style={{ marginRight: 8 }}>{n}</span>{title}</div>
      <div className="prose">{children}</div>
    </div>
  );
}

export default function MethodologyPage() {
  const [info, setInfo] = useState(null);
  useEffect(() => { simulationAPI.datasetInfo().then(r => setInfo(r.data)).catch(() => {}); }, []);
  const split = info?.split;
  const vms = info?.evaluation_vms?.vms || [];

  return (
    <div>
      <PageHeader title="Methodology"
        subtitle="Research question, data, models, schedulers, metrics, statistics — and what the study cannot show." />

      <Section n="01" title="Research question">
        <p>
          Can short-term forecasts of resource demand make an autoscaler provision capacity <strong>before</strong> load
          arrives, and so leave less demand unmet than a reactive autoscaler <strong>at the same cost</strong>?
        </p>
        <p>
          Two separate questions are tested: (1) are the forecasts better than naive baselines, and (2) do better
          forecasts translate into better scheduling once capacity cost is held equal?
        </p>
      </Section>

      <Section n="02" title="Data">
        <p>
          Real traces from the <strong>Bitbrains GWA-T-12 fastStorage</strong> dataset (business-critical VMs,
          5-minute samples; Shen et al., CCGrid 2015). Each VM gives four signals on a 0–100 scale: CPU %,
          memory used / provisioned, and network and disk throughput scaled by their 99th percentile
          (computed on the training part only).
        </p>
        {info && (
          <div className="grid-4" style={{ margin: '14px 0' }}>
            <StatBox label="Training VM" value={`VM ${info.primary_vm}`} sub={`${info.n_steps} steps`} />
            <StatBox label="Train" value={`${split.train.days} days`} sub={`steps ${split.train.start}–${split.train.end}`} />
            <StatBox label="Validation" value={`${split.val.days} days`} sub={`steps ${split.val.start}–${split.val.end}`} />
            <StatBox label="Test" value={`${split.test.days} days`} sub={`steps ${split.test.start}–${split.test.end}`} />
          </div>
        )}
        <p>
          <strong>Unseen VMs:</strong> {vms.length || 'N'} more VMs were drawn at random (fixed seed) from the
          archive, keeping only busy, full-length traces. {info?.evaluation_vms?.selection && (
            <span className="text-muted">Rule: {info.evaluation_vms.selection}.</span>)}
          {' '}Models never train on them; they test whether results generalise.
        </p>
      </Section>

      <Section n="03" title="Leak-free split (the most important design decision)">
        <ul>
          <li>Every trace is split <strong>in time order</strong>: 70% train, 10% validation, 20% test. Nothing is shuffled.</li>
          <li><strong>Train:</strong> model parameters and scalers. <strong>Validation:</strong> CNN-BiLSTM early stopping, ensemble settings, choosing the scheduling model. <strong>Test:</strong> every reported number.</li>
          <li>A forecast for time t may read history before t (from any segment) — that is the past — but no parameter is ever fitted on test targets.</li>
          <li>The earlier version shuffled overlapping windows before splitting and simulated schedulers on training data; those numbers were inflated and are archived, not reported.</li>
        </ul>
      </Section>

      <Section n="04" title="Forecasting models">
        <ul>
          <li><strong>CNN-BiLSTM (proposed)</strong> — convolution + two bidirectional LSTM layers + attention over engineered features, with per-window normalisation, a change-from-last-value target, P50 and P90 outputs, trained on several VMs and early-stopped on validation loss. See the CNN-BiLSTM page.</li>
          <li><strong>Persistence</strong> and <strong>moving average</strong> — naive baselines every model must beat.</li>
          <li><strong>GBR</strong> (ML baseline) — gradient boosting on the last 20 steps (100 minutes), predicting the change from the last value for t+1…t+5.</li>
          <li><strong>ARIMA</strong> (statistical baseline) — one per resource; order by AIC on training data; parameters then fixed.</li>
          <li><strong>Adaptive ensemble</strong> (contribution under test) — CNN-BiLSTM and GBR combined with weights set by each model's recent errors.</li>
        </ul>
        <p>All models receive the same {info?.context_size ?? 64}-step history and forecast {info?.forecast_horizon ?? 5} steps (25 minutes).</p>
      </Section>

      <Section n="05" title="Capacity model and schedulers">
        <p>
          The service runs <em>n</em> identical units; each unit serves 10 points of every resource, so
          utilisation = demand ÷ (n × 10). Every scheduler uses the <strong>same sizing rule</strong> — the
          fewest units that keep the busiest resource at or below the target utilisation — the same
          scale-down stabilisation (30 minutes, like the Kubernetes HPA) and the same start-up delay for new
          units (5 or 15 minutes). They differ only in <em>which demand they plan for</em>:
        </p>
        <ul>
          <li><strong>Reactive</strong> — the demand just observed (standard target-tracking autoscaler).</li>
          <li><strong>Predictive</strong> — the forecast peak over the steps the decision will cover.</li>
          <li><strong>Adaptive margin</strong> (optional) — adds the 90th percentile of the scheduler's own recent under-forecasts (last 24 h), so it plans for "forecast + typical miss". Applied to persistence it gives a fair <em>reactive + margin</em> baseline.</li>
          <li><strong>Oracle</strong> — the true future demand: the best any forecast could do (upper bound).</li>
          <li><strong>Anomaly headroom</strong> (ablation) — lowers the target by 10% when an Isolation Forest / z-score detector flags the latest step.</li>
        </ul>
      </Section>

      <Section n="06" title="Metrics">
        <ul>
          <li><strong>MAE / RMSE</strong> in percentage points, per resource and averaged over the four.</li>
          <li><strong>Skill</strong> = 1 − MAE / MAE(persistence) on the same windows. &gt; 0 means better than repeating the last value.</li>
          <li><strong>CPU R²</strong> (median across VMs). R² is not used as a headline for network/disk: they are near zero most of the time, which makes R² unstable.</li>
          <li><strong>Unmet demand</strong> — % of steps where demand exceeded capacity on any resource (the service-level metric).</li>
          <li><strong>Average capacity</strong> — the cost. <strong>Unmet at equal cost</strong> compares schedulers at the same average capacity.</li>
        </ul>
      </Section>

      <Section n="07" title="Statistics">
        <ul>
          <li>Each VM is one independent sample (overlapping windows of one trace are not independent).</li>
          <li>Means with 95% percentile-bootstrap confidence intervals across VMs.</li>
          <li>Paired Wilcoxon signed-rank tests across VMs; Holm–Bonferroni correction for the family of comparisons.</li>
          <li>Tuning was done on validation data only; the test segment was not used to choose models or settings.</li>
        </ul>
      </Section>

      <Section n="08" title="Limitations">
        <ul>
          <li>Simulation, not a live cluster: start-up delay, unit size and the capacity model are simplifications.</li>
          <li>One dataset (Bitbrains fastStorage) with 5-minute sampling; sub-minute bursts are invisible.</li>
          <li>The training VMs are a small sample of the 1,250 in the archive; results on other workload types (e.g. very spiky or idle VMs) may differ — see "Accuracy vs workload level" on the Results page.</li>
          <li>Memory, network and disk are low on most VMs, so CPU drives most scaling decisions.</li>
          <li>Unmet demand counts steps, not the size of the shortfall or request latency.</li>
        </ul>
      </Section>

      {info?.resource_stats && (
        <div className="card">
          <div className="section-title">Training VM — resource levels</div>
          <div className="grid-4">
            {Object.entries(info.resource_stats).map(([k, v]) => (
              <StatBox key={k} label={k} value={`${fmt(v.mean, 1)}%`} sub={`max ${fmt(v.max, 1)}%`} />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
