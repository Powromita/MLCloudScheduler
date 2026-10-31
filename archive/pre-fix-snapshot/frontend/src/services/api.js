// src/services/api.js — updated with anomaly endpoints
import axios from 'axios';

const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';

const api = axios.create({
  baseURL: BASE_URL,
  headers: { 'Content-Type': 'application/json' },
  timeout: 300000,  // 5 min for train-all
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

// ── Simulation ──────────────────────────────────────────────
export const simulationAPI = {
  generate: (data) => api.post('/simulation/generate/', data),
  listRuns: () => api.get('/simulation/runs/'),
  getRun:   (id) => api.get(`/simulation/runs/${id}/`),
  deleteRun:(id) => api.delete(`/simulation/runs/${id}/`),
  previewTrace: (pattern, steps, seed) => api.get('/simulation/trace-preview/', {
    params: { pattern, steps, seed },
  }),
};

// ── Scheduler ───────────────────────────────────────────────
export const schedulerAPI = {
  runReactive:   (data) => api.post('/scheduler/reactive/', data),
  runPredictive: (data) => api.post('/scheduler/predictive/', data),
  compare:       (data) => api.post('/scheduler/compare/', data),
  listRuns:      () => api.get('/scheduler/runs/'),
  getRun:        (id) => api.get(`/scheduler/runs/${id}/`),
};

// ── ML Model ────────────────────────────────────────────────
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
};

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
