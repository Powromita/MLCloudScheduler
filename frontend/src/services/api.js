// src/services/api.js — REST client for the Django backend
import axios from 'axios';

export const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';

const api = axios.create({
  baseURL: BASE_URL,
  headers: { 'Content-Type': 'application/json' },
  timeout: 600000,  // training and multi-VM validation can take several minutes
});

export function getApiErrorMessage(error, fallback = 'Request failed') {
  const responseData = error?.response?.data;
  if (typeof responseData === 'string' && responseData.trim()) return responseData;
  if (responseData?.error) return responseData.error;
  if (responseData && typeof responseData === 'object') {
    const firstField = Object.values(responseData).find(value => Array.isArray(value) && value.length);
    if (firstField) return String(firstField[0]);
  }
  return error?.message || fallback;
}

// ── Simulation / dataset ────────────────────────────────────
export const simulationAPI = {
  generate: (data) => api.post('/simulation/generate/', data),
  listRuns: () => api.get('/simulation/runs/'),
  getRun:   (id) => api.get(`/simulation/runs/${id}/`),
  deleteRun:(id) => api.delete(`/simulation/runs/${id}/`),
  previewTrace: (pattern, steps, seed) => api.get('/simulation/trace-preview/', {
    params: { pattern, steps, seed },
  }),
  datasetInfo: () => api.get('/simulation/dataset-info/'),
};

// ── Scheduler ───────────────────────────────────────────────
// Every run uses a slice of the held-out test period; `seed` is the start offset.
export const schedulerAPI = {
  runReactive:   (data) => api.post('/scheduler/reactive/', data),
  runPredictive: (data) => api.post('/scheduler/predictive/', data),
  compare:       (data) => api.post('/scheduler/compare/', data),
  whatIf:        (data) => api.post('/scheduler/what-if/', data, { timeout: 120000 }),
  realSlice:     (params) => api.get('/scheduler/real-slice/', { params }),
  listRuns:      () => api.get('/scheduler/runs/'),
  getRun:        (id) => api.get(`/scheduler/runs/${id}/`),
};

// ── ML models ───────────────────────────────────────────────
export const mlAPI = {
  train:          (data) => api.post('/ml/train/', data),
  trainAll:       ()     => api.post('/ml/train/', { model_type: 'all' }),
  status:         ()     => api.get('/ml/status/'),
  history:        (mt)   => api.get('/ml/history/', { params: mt ? { model_type: mt } : {} }),
  predict:        (data) => api.post('/ml/predict/', data),
  predictAll:     (data) => api.post('/ml/predict-all/', data),
  compareModels:  (data) => api.post('/ml/compare-models/', data),
  comparisonList: ()     => api.get('/ml/compare-models/'),
  runStatisticalValidation: (data) => api.post('/ml/statistical-validation/', data),
  getStatisticalValidation: ()     => api.get('/ml/statistical-validation/'),
  experimentResults: ()  => api.get('/ml/experiment-results/'),
  explain:        (data) => api.post('/ml/explain/', data),
  figureUrl: (name)      => `${BASE_URL}/ml/experiment-results/figures/${name}/`,
};

// ── Background jobs (training, multi-VM validation) ─────────
export const jobsAPI = {
  get:  (id)     => api.get(`/jobs/${id}/`),
  list: (params) => api.get('/jobs/', { params }),
};

export const healthAPI = {
  get: () => api.get('/health/'),
};

const sleep = (ms) => new Promise(r => setTimeout(r, ms));

/**
 * Start-or-join helper for endpoints that answer 202 {job_id} (or 409 {job} when
 * another job is running). Polls until the job finishes and returns the job.
 */
export async function runJob(start, { onUpdate, intervalMs = 3000 } = {}) {
  let jobId;
  try {
    const res = await start();
    jobId = res.data.job_id;
    onUpdate?.(res.data.job);
  } catch (e) {
    const running = e?.response?.status === 409 ? e.response.data?.job : null;
    if (!running) throw e;
    jobId = running.id;
    onUpdate?.(running);
  }
  for (;;) {
    const { data: job } = await jobsAPI.get(jobId);
    onUpdate?.(job);
    if (job.status === 'completed') return job;
    if (job.status === 'failed') throw new Error(job.error?.split('\n')[0] || 'Job failed');
    await sleep(intervalMs);
  }
}

// ── Metrics ─────────────────────────────────────────────────
export const metricsAPI = {
  list:    (params) => api.get('/metrics/', { params }),
  summary: () => api.get('/metrics/summary/'),
};

// ── Evaluation ──────────────────────────────────────────────
export const evaluationAPI = {
  run:        (data)    => api.post('/evaluation/run/', data),
  list:       ()        => api.get('/evaluation/'),
  comparison: (pattern) => api.get('/evaluation/comparison/', { params: pattern ? { pattern } : {} }),
};

// ── Anomaly ─────────────────────────────────────────────────
export const anomalyAPI = {
  logs:    () => api.get('/anomaly/logs/'),
  summary: () => api.get('/anomaly/summary/'),
};

export default api;
