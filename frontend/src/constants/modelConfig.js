// Shared labels, colours and formatting for models, resources and schedulers.
// Keep in sync with model/config.py (the backend's single source of truth).

export const RESOURCES = [
  { key: 'cpu',     label: 'CPU',     short: 'CPU'  },
  { key: 'memory',  label: 'Memory',  short: 'MEM'  },
  { key: 'network', label: 'Network', short: 'NET'  },
  { key: 'disk',    label: 'Disk',    short: 'DISK' },
];


export const BASELINE_MODELS = ['persistence', 'moving_average'];
export const LEARNED_MODELS  = ['nlinear', 'gbr', 'arima', 'lstm', 'combined'];
export const ALL_MODELS      = [...BASELINE_MODELS, ...LEARNED_MODELS];

// role: 'proposed' (main model), 'ensemble' (experimental, work in progress),
//       'baseline' (ML / statistical baseline), 'naive' (naive reference)
export const MODEL_META = {
  persistence: {
    label: 'Persistence', color: '#8a8a8a', badge: 'badge-blue', baseline: true, role: 'naive',
    desc: 'Naive baseline — every future step equals the last observed value',
  },
  moving_average: {
    label: 'Moving avg', color: '#b0b0b0', badge: 'badge-blue', baseline: true, role: 'naive',
    desc: 'Naive baseline — every future step equals the mean of the last 30 minutes',
  },
  nlinear: {
    label: 'NLinear', color: '#c08457', badge: 'badge-yellow', role: 'baseline',
    desc: 'Linear baseline — one linear layer per resource on the last 64 steps minus the last value',
  },
  gbr: {
    label: 'GBR', color: 'var(--blue)', badge: 'badge-blue', role: 'baseline',
    desc: 'ML baseline — gradient boosting on the last 20 steps; predicts change from the last value',
  },
  lstm: {
    label: 'CNN-BiLSTM', color: 'var(--purple)', badge: 'badge-purple', role: 'proposed',
    desc: 'Proposed model — CNN + BiLSTM + attention with per-window normalisation; P50 and P90 forecasts',
  },
  arima: {
    label: 'ARIMA', color: 'var(--yellow)', badge: 'badge-yellow', role: 'baseline',
    desc: 'Statistical baseline — per-resource ARIMA, order chosen by AIC on training data',
  },
  combined: {
    label: 'Adaptive ensemble', color: 'var(--green)', badge: 'badge-green', role: 'ensemble',
    desc: 'Experimental — CNN-BiLSTM + GBR weighted by their recent errors (work in progress)',
  },
};

export const ROLE_META = {
  proposed: { label: 'proposed', badge: 'badge-green' },
  ensemble: { label: 'experimental', badge: 'badge-yellow' },
  baseline: { label: 'baseline', badge: 'badge-blue' },
  naive: { label: 'naive baseline', badge: 'badge-purple' },
};

export const roleOf = (model) => MODEL_META[model]?.role ?? 'baseline';

// Plain hex colours for Chart.js (CSS variables don't work inside canvas).
export const CHART_COLORS = {
  actual: '#ffffff',
  persistence: '#8a8a8a',
  moving_average: '#b0b0b0',
  nlinear: '#c08457',
  gbr: '#4f8ef7',
  lstm: '#a77bf3',
  arima: '#e0b341',
  combined: '#3fbf7f',
  reactive: '#e05d5d',
  predictive: '#3fbf7f',
  oracle: '#9aa0a6',
};

const SCHEDULER_LABELS = {
  reactive: 'Reactive (baseline)',
  predictive: 'Predictive (proposed)',
  oracle: 'Oracle (perfect forecast)',
};

export function schedulerLabel(name) {
  if (SCHEDULER_LABELS[name]) return SCHEDULER_LABELS[name];
  if (!name?.startsWith('predictive:')) return name;
  const [model, ...extras] = name.slice('predictive:'.length).split('+');
  const base = model === 'persistence' ? 'Reactive' : `Predictive (${MODEL_META[model]?.label ?? model})`;
  const tags = extras.map(e => (e === 'margin' ? 'adaptive margin' : e === 'anomaly' ? 'anomaly headroom' : e));
  return tags.length ? `${base} + ${tags.join(' + ')}` : base;
}

export const fmt = (v, digits = 2) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(digits));
export const fmtPct = (v, digits = 1) => (v == null ? '—' : `${(v * 100).toFixed(digits)}%`);
export const fmtP = (p) => (p == null ? '—' : p < 0.001 ? '< 0.001' : p.toFixed(3));

/** CSS class: green when `value` beats `reference` (lower is better unless higherIsBetter). */
export function deltaClass(value, reference, higherIsBetter = false) {
  if (value == null || reference == null || value === reference) return '';
  const better = higherIsBetter ? value > reference : value < reference;
  return better ? 'text-good' : 'text-bad';
}

/** Best epoch (lowest val_loss) from a training history list. */
export function bestEpoch(history) {
  if (!Array.isArray(history) || !history.length) return null;
  return history.reduce((best, h) => (h.val_loss < best.val_loss ? h : best), history[0]).epoch;
}

/** Scatter points {x: mean CPU, y: skill} for one model from summary.per_vm. */
export function skillVsLoadPoints(perVm, model) {
  if (!Array.isArray(perVm)) return [];
  return perVm
    .filter(r => r?.skill?.[model] != null && r.mean_cpu != null)
    .map(r => ({ x: r.mean_cpu, y: r.skill[model], vm: r.vm }));
}

/** Ablation rows with the change in test MAE relative to the full model. */
export function ablationRows(ablation) {
  const variants = ablation?.variants;
  if (!Array.isArray(variants) || !variants.length) return [];
  const full = variants.find(v => v.name === 'full') ?? variants[0];
  return variants.map(v => ({
    ...v,
    delta_mae: v.test_mae_mean != null && full.test_mae_mean != null
      ? v.test_mae_mean - full.test_mae_mean : null,
  }));
}

/** Rows for the per-resource accuracy view: [{ model, label, cpu, memory, network, disk }]. */
export function perResourceRows(forecast, models = ALL_MODELS) {
  if (!forecast) return [];
  return models
    .filter(m => forecast[m]?.mae_by_resource)
    .map(m => ({
      model: m,
      label: MODEL_META[m]?.label ?? m,
      ...Object.fromEntries(RESOURCES.map(r => [r.key, forecast[m].mae_by_resource[r.key] ?? null])),
    }));
}

/**
 * Chart series for an "explain a forecast" response: history steps, attention spread
 * over the steps each weight covers, and the forecast continuing after the history.
 */
export function explainSeries(explain, resource = 'cpu') {
  if (!explain?.history?.[resource]) return null;
  const hist = explain.history[resource];
  const span = explain.attention_step_span || 1;
  const T = hist.length;
  const att = new Array(T).fill(null);
  (explain.attention || []).forEach((w, i) => {
    for (let k = 0; k < span; k++) {
      const idx = T - (explain.attention.length - i) * span + k;
      if (idx >= 0 && idx < T) att[idx] = w;
    }
  });
  const p50 = explain.p50?.[resource] || [];
  const p90 = explain.p90?.[resource] || [];
  const H = p50.length;
  const labels = [...Array.from({ length: T }, (_, i) => i - T + 1), ...Array.from({ length: H }, (_, i) => `+${i + 1}`)];
  const pad = (arr, before) => [...new Array(before).fill(null), ...arr];
  return {
    labels,
    history: [...hist, ...new Array(H).fill(null)],
    attention: [...att, ...new Array(H).fill(null)],
    p50: pad([hist[T - 1], ...p50], T - 1),
    p90: pad([hist[T - 1], ...p90], T - 1),
  };
}
