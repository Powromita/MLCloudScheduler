export const RESOURCE_CONFIG = [
  { key: 'cpu', label: 'CPU', field: 'cpu_r2' },
  { key: 'memory', label: 'MEM', field: 'mem_r2' },
  { key: 'network', label: 'NET', field: 'net_r2' },
  { key: 'disk', label: 'DISK', field: 'disk_r2' },
];

export const MODEL_META = {
  gbr: {
    label: 'GBR',
    color: 'var(--accent)',
    badge: 'badge-blue',
    icon: '🌲',
    desc: 'MultiOutput GradientBoosting Regressor',
  },
  lstm: {
    label: 'LSTM',
    color: 'var(--purple)',
    badge: 'badge-purple',
    icon: '🧠',
    desc: 'Multi-Resource LSTM (20×4 → 5×4)',
  },
  arima: {
    label: 'ARIMA',
    color: 'var(--yellow)',
    badge: 'badge-yellow',
    icon: '📈',
    desc: 'Per-Channel ARIMA (independent per resource)',
  },
  combined: {
    label: 'Combined',
    color: 'var(--green)',
    badge: 'badge-green',
    icon: '⚡',
    desc: 'Hybrid Ensemble (per-resource inverse-RMSE)',
  },
};
