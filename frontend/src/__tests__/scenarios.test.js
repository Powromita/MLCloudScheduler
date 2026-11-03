import { describe, it, expect } from 'vitest';
import { HISTORY_STEPS, SCENARIOS, generateScenario, parseValues } from '../constants/scenarios';

describe('what-if scenarios', () => {
  it('generates all four resources with history in front', () => {
    for (const kind of Object.keys(SCENARIOS)) {
      const s = generateScenario(kind, { steps: 48 });
      for (const key of ['cpu', 'memory', 'network', 'disk']) {
        expect(s[key]).toHaveLength(HISTORY_STEPS + 48);
        expect(Math.min(...s[key])).toBeGreaterThanOrEqual(0);
        expect(Math.max(...s[key])).toBeLessThanOrEqual(100);
      }
    }
  });

  it('is reproducible for a seed and moves between base and peak', () => {
    const levels = { cpu: { base: 20, peak: 80 }, memory: { base: 10, peak: 10 },
                     network: { base: 0, peak: 50 }, disk: { base: 5, peak: 5 } };
    const a = generateScenario('spike', { steps: 100, levels, noise: 0, seed: 3 });
    const b = generateScenario('spike', { steps: 100, levels, noise: 0, seed: 3 });
    expect(a).toEqual(b);
    expect(Math.min(...a.cpu)).toBe(20);
    expect(Math.max(...a.cpu)).toBe(80);
  });

  it('parses typed values and clips them to 0–100', () => {
    expect(parseValues('10, 20 30;40\n150 -5 abc')).toEqual([10, 20, 30, 40, 100, 0]);
    expect(parseValues('')).toEqual([]);
  });
});
