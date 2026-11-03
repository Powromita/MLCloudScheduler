// src/constants/scenarios.js — synthetic workloads for the What-if Simulator
import { RESOURCES } from './modelConfig';

// The models read 64 steps (5.3 h) of history before the first decision.
export const HISTORY_STEPS = 64;

export const SCENARIOS = {
  bursts: { label: 'Repeating bursts', desc: 'A 20-minute burst every 2 hours. The history contains earlier bursts, so a forecaster can learn the rhythm.' },
  spike:  { label: 'Sudden spike',     desc: 'Load jumps to its peak in one step, stays for an hour, then drops. Nothing warns of it in advance.' },
  ramp:   { label: 'Steep ramp',       desc: 'Load climbs to its peak over one hour, holds, then falls back.' },
  wave:   { label: 'Daily-style wave', desc: 'Smooth rise and fall with a 6-hour period, like a day-night cycle compressed.' },
  steady: { label: 'Steady load',      desc: 'Flat load with noise only. Every scheduler should do well.' },
};

export const DEFAULT_LEVELS = {
  cpu:     { base: 30, peak: 80 },
  memory:  { base: 40, peak: 65 },
  network: { base: 20, peak: 90 },
  disk:    { base: 10, peak: 45 },
};

// Shape in [0, 1] at measured step s (negative s = history), t = absolute index.
function shape(kind, s, t, steps) {
  switch (kind) {
    case 'bursts': return t % 24 < 4 ? 1 : 0;
    case 'spike': {
      const at = Math.round(steps * 0.3);
      return s >= at && s < at + 12 ? 1 : 0;
    }
    case 'ramp': {
      const at = Math.round(steps * 0.25), rise = 12, hold = 36;
      if (s < at) return 0;
      if (s < at + rise) return (s - at) / rise;
      if (s < at + rise + hold) return 1;
      if (s < at + 2 * rise + hold) return 1 - (s - at - rise - hold) / rise;
      return 0;
    }
    case 'wave': return 0.5 - 0.5 * Math.cos((2 * Math.PI * t) / 72);
    default: return 0;
  }
}

// Small seeded RNG (mulberry32) + Box-Muller, so a scenario is reproducible.
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const clip = v => Math.min(100, Math.max(0, v));

/** Return {cpu: [...], memory: [...], network: [...], disk: [...]} of length HISTORY_STEPS + steps. */
export function generateScenario(kind, { steps = 144, levels = DEFAULT_LEVELS, noise = 2, seed = 1 } = {}) {
  const rand = rng(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(rand() || 1e-9)) * Math.cos(2 * Math.PI * rand());
  const total = HISTORY_STEPS + steps;
  const out = Object.fromEntries(RESOURCES.map(r => [r.key, []]));
  for (let t = 0; t < total; t++) {
    const f = shape(kind, t - HISTORY_STEPS, t, steps);
    for (const { key } of RESOURCES) {
      const { base, peak } = levels[key];
      out[key].push(Math.round(clip(base + (peak - base) * f + noise * gauss()) * 100) / 100);
    }
  }
  return out;
}

/** Parse "30, 32 35\n40" into numbers on 0–100; returns [] for empty input. */
export function parseValues(text) {
  return (text || '')
    .split(/[\s,;]+/)
    .filter(Boolean)
    .map(Number)
    .filter(Number.isFinite)
    .map(clip);
}
