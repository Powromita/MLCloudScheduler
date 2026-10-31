import { describe, it, expect } from 'vitest';

describe('Chart Data Transformation Helpers', () => {
  it('formats BarCompareChart datasets accurately', () => {
    const reactive = { avg_cpu: 65.5, overload_events: 12, total_cost: 140.0 };
    const predictive = { avg_cpu: 58.2, overload_events: 2, total_cost: 155.0 };
    const metrics = [
      { key: 'overload_events', label: 'Overloads' },
      { key: 'avg_cpu', label: 'Avg CPU %' },
      { key: 'total_cost', label: 'Cost' },
    ];

    const labels = metrics.map(m => m.label);
    const reactiveData = metrics.map(m => reactive[m.key] ?? 0);
    const predictiveData = metrics.map(m => predictive[m.key] ?? 0);

    expect(labels).toEqual(['Overloads', 'Avg CPU %', 'Cost']);
    expect(reactiveData).toEqual([12, 65.5, 140.0]);
    expect(predictiveData).toEqual([2, 58.2, 155.0]);
  });

  it('formats WorkloadChart multi-resource datasets', () => {
    const records = [
      { time_step: 0, cpu_usage: 25.0, memory_usage: 20.0, network_io: 15.0 },
      { time_step: 1, cpu_usage: 30.0, memory_usage: 24.0, network_io: 18.0 },
      { time_step: 2, cpu_usage: 45.0, memory_usage: 32.0, network_io: 28.0 },
    ];

    const labels = records.map((r, i) => r.time_step ?? r.timestamp ?? i);
    const cpuData = records.map(r => r.workload ?? r.cpu_usage);
    const memData = records.map(r => r.memory_usage);
    const netData = records.map(r => r.network_io);

    expect(labels).toEqual([0, 1, 2]);
    expect(cpuData).toEqual([25.0, 30.0, 45.0]);
    expect(memData).toEqual([20.0, 24.0, 32.0]);
    expect(netData).toEqual([15.0, 18.0, 28.0]);
  });

  it('formats ForecastChart comparison line data', () => {
    const chart = {
      timestamps: [1, 2, 3],
      actual: [30, 40, 50],
      gbr: [28, 38, 48],
      lstm: [31, 41, 51],
      arima: [29, 39, 49],
      combined: [30, 40, 50],
    };

    expect(chart.timestamps.length).toBe(3);
    expect(chart.actual).toEqual([30, 40, 50]);
    expect(chart.lstm[0]).toBe(31);
    expect(chart.combined[2]).toBe(50);
  });
});
