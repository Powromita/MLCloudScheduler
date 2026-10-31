import { describe, it, expect } from 'vitest';
import {
  ALL_MODELS, BASELINE_MODELS, LEARNED_MODELS, MODEL_META, RESOURCES,
  ROLE_META, ablationRows, explainSeries, perResourceRows, bestEpoch, deltaClass, fmt, fmtP, fmtPct, roleOf, schedulerLabel, skillVsLoadPoints,
} from '../constants/modelConfig';

describe('model configuration', () => {
  it('describes every model, baselines first', () => {
    expect(ALL_MODELS).toEqual([...BASELINE_MODELS, ...LEARNED_MODELS]);
    for (const m of ALL_MODELS) expect(MODEL_META[m]?.label).toBeTruthy();
    expect(MODEL_META.persistence.baseline).toBe(true);
  });

  it('lists resources in backend order', () => {
    expect(RESOURCES.map(r => r.key)).toEqual(['cpu', 'memory', 'network', 'disk']);
  });
});

describe('scheduler labels', () => {
  it('names experiment schedulers readably', () => {
    expect(schedulerLabel('reactive')).toBe('Reactive (baseline)');
    expect(schedulerLabel('predictive:gbr')).toBe('Predictive (GBR)');
    expect(schedulerLabel('predictive:gbr+margin')).toBe('Predictive (GBR) + adaptive margin');
    expect(schedulerLabel('predictive:persistence+margin')).toBe('Reactive + adaptive margin');
    expect(schedulerLabel('predictive:lstm+margin+anomaly'))
      .toBe('Predictive (CNN-BiLSTM) + adaptive margin + anomaly headroom');
  });
});

describe('formatting', () => {
  it('formats numbers, percentages and p-values', () => {
    expect(fmt(1.23456)).toBe('1.23');
    expect(fmt(null)).toBe('—');
    expect(fmtPct(0.087)).toBe('8.7%');
    expect(fmtP(0.0004)).toBe('< 0.001');
    expect(fmtP(0.0213)).toBe('0.021');
    expect(fmtP(null)).toBe('—');
  });

  it('colours deltas by direction', () => {
    expect(deltaClass(1, 2)).toBe('text-good');
    expect(deltaClass(3, 2)).toBe('text-bad');
    expect(deltaClass(3, 2, true)).toBe('text-good');
    expect(deltaClass(null, 2)).toBe('');
  });
});

describe('research helpers', () => {
  it('assigns roles with the CNN-BiLSTM as the proposed model', () => {
    expect(roleOf('lstm')).toBe('proposed');
    expect(roleOf('combined')).toBe('ensemble');
    expect(roleOf('gbr')).toBe('baseline');
    expect(roleOf('persistence')).toBe('naive');
    expect(MODEL_META.lstm.label).toBe('CNN-BiLSTM');
    for (const m of ALL_MODELS) expect(ROLE_META[roleOf(m)]).toBeTruthy();
  });

  it('finds the best epoch by validation loss', () => {
    expect(bestEpoch([{ epoch: 1, val_loss: 0.5 }, { epoch: 2, val_loss: 0.3 }, { epoch: 3, val_loss: 0.4 }])).toBe(2);
    expect(bestEpoch([])).toBeNull();
    expect(bestEpoch(undefined)).toBeNull();
  });

  it('builds skill-vs-load points and skips missing values', () => {
    const perVm = [
      { vm: 'a', mean_cpu: 10, skill: { lstm: 0.1 } },
      { vm: 'b', mean_cpu: 80, skill: { lstm: null } },
      { vm: 'c', mean_cpu: 50, skill: { gbr: 0.2 } },
    ];
    expect(skillVsLoadPoints(perVm, 'lstm')).toEqual([{ x: 10, y: 0.1, vm: 'a' }]);
    expect(skillVsLoadPoints(null, 'lstm')).toEqual([]);
  });

  it('computes ablation deltas against the full model', () => {
    const rows = ablationRows({ variants: [
      { name: 'full', test_mae_mean: 4.0 },
      { name: 'no_cnn', test_mae_mean: 4.5 },
      { name: 'broken', test_mae_mean: null },
    ] });
    expect(rows[0].delta_mae).toBe(0);
    expect(rows[1].delta_mae).toBeCloseTo(0.5);
    expect(rows[2].delta_mae).toBeNull();
    expect(ablationRows(null)).toEqual([]);
  });
});

describe('per-resource rows', () => {
  it('builds one row per model with MAE per resource', () => {
    const forecast = {
      gbr: { mae_by_resource: { cpu: 5, memory: 2, network: 1, disk: 0.5 } },
      lstm: { mae_by_resource: { cpu: 4, memory: 2.5, network: 1.2, disk: 0.4 } },
      arima: {},
    };
    const rows = perResourceRows(forecast);
    expect(rows.map(r => r.model)).toEqual(['gbr', 'lstm']);
    expect(rows[1]).toMatchObject({ label: 'CNN-BiLSTM', cpu: 4, disk: 0.4 });
    expect(perResourceRows(null)).toEqual([]);
  });
});

describe('explain series', () => {
  const explain = {
    attention: [0.25, 0.75], attention_step_span: 2,
    history: { cpu: [10, 20, 30, 40] },
    p50: { cpu: [41, 42] }, p90: { cpu: [45, 46] },
  };

  it('spreads each attention weight over the steps it covers', () => {
    const s = explainSeries(explain);
    expect(s.attention.slice(0, 4)).toEqual([0.25, 0.25, 0.75, 0.75]);
    expect(s.attention.slice(4)).toEqual([null, null]);
  });

  it('continues the forecast from the last observed value', () => {
    const s = explainSeries(explain);
    expect(s.labels).toEqual([-3, -2, -1, 0, '+1', '+2']);
    expect(s.history).toEqual([10, 20, 30, 40, null, null]);
    expect(s.p50).toEqual([null, null, null, 40, 41, 42]);
    expect(s.p90[5]).toBe(46);
  });

  it('returns null without data', () => {
    expect(explainSeries(null)).toBeNull();
  });
});
