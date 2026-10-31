import { describe, it, expect, vi, beforeEach } from 'vitest';
import api, {
  runJob, jobsAPI, healthAPI,
  simulationAPI,
  schedulerAPI,
  mlAPI,
  metricsAPI,
  evaluationAPI,
  anomalyAPI,
} from '../services/api';

describe('Frontend API Service Layer', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  describe('Axios Client Defaults', () => {
    it('has timeout and base header configured', () => {
      expect(api.defaults.timeout).toBe(600000);
      expect(api.defaults.headers['Content-Type']).toBe('application/json');
    });
  });

  describe('simulationAPI', () => {
    it('calls generate with payload', async () => {
      const spy = vi.spyOn(api, 'post').mockResolvedValue({ data: { id: 1 } });
      const payload = { pattern: 'bitbrains_trace', steps: 100, seed: 42 };
      const res = await simulationAPI.generate(payload);
      expect(spy).toHaveBeenCalledWith('/simulation/generate/', payload);
      expect(res.data.id).toBe(1);
    });

    it('calls listRuns', async () => {
      const spy = vi.spyOn(api, 'get').mockResolvedValue({ data: [] });
      await simulationAPI.listRuns();
      expect(spy).toHaveBeenCalledWith('/simulation/runs/');
    });

    it('calls getRun with id', async () => {
      const spy = vi.spyOn(api, 'get').mockResolvedValue({ data: { id: 5 } });
      await simulationAPI.getRun(5);
      expect(spy).toHaveBeenCalledWith('/simulation/runs/5/');
    });

    it('calls deleteRun with id', async () => {
      const spy = vi.spyOn(api, 'delete').mockResolvedValue({ status: 204 });
      await simulationAPI.deleteRun(5);
      expect(spy).toHaveBeenCalledWith('/simulation/runs/5/');
    });

    it('calls previewTrace with params', async () => {
      const spy = vi.spyOn(api, 'get').mockResolvedValue({ data: {} });
      await simulationAPI.previewTrace('bitbrains_trace', 50, 1);
      expect(spy).toHaveBeenCalledWith('/simulation/trace-preview/', {
        params: { pattern: 'bitbrains_trace', steps: 50, seed: 1 },
      });
    });
  });

  describe('schedulerAPI', () => {
    it('calls runReactive with data', async () => {
      const spy = vi.spyOn(api, 'post').mockResolvedValue({ data: {} });
      const payload = { pattern: 'bitbrains_trace', steps: 100 };
      await schedulerAPI.runReactive(payload);
      expect(spy).toHaveBeenCalledWith('/scheduler/reactive/', payload);
    });

    it('calls runPredictive with data', async () => {
      const spy = vi.spyOn(api, 'post').mockResolvedValue({ data: {} });
      const payload = { pattern: 'bitbrains_trace', steps: 100 };
      await schedulerAPI.runPredictive(payload);
      expect(spy).toHaveBeenCalledWith('/scheduler/predictive/', payload);
    });

    it('calls compare with data', async () => {
      const spy = vi.spyOn(api, 'post').mockResolvedValue({ data: {} });
      const payload = { pattern: 'bitbrains_trace', steps: 100 };
      await schedulerAPI.compare(payload);
      expect(spy).toHaveBeenCalledWith('/scheduler/compare/', payload);
    });

    it('calls listRuns and getRun', async () => {
      const spy = vi.spyOn(api, 'get').mockResolvedValue({ data: {} });
      await schedulerAPI.listRuns();
      expect(spy).toHaveBeenCalledWith('/scheduler/runs/');
      await schedulerAPI.getRun(10);
      expect(spy).toHaveBeenCalledWith('/scheduler/runs/10/');
    });
  });

  describe('mlAPI', () => {
    it('calls train and trainAll', async () => {
      const spy = vi.spyOn(api, 'post').mockResolvedValue({ data: {} });
      await mlAPI.train({ model_type: 'gbr' });
      expect(spy).toHaveBeenCalledWith('/ml/train/', { model_type: 'gbr' });
      await mlAPI.trainAll();
      expect(spy).toHaveBeenCalledWith('/ml/train/', { model_type: 'all' });
    });

    it('calls status and history', async () => {
      const spy = vi.spyOn(api, 'get').mockResolvedValue({ data: {} });
      await mlAPI.status();
      expect(spy).toHaveBeenCalledWith('/ml/status/');
      await mlAPI.history('lstm');
      expect(spy).toHaveBeenCalledWith('/ml/history/', { params: { model_type: 'lstm' } });
    });

    it('calls predict and predictAll', async () => {
      const spy = vi.spyOn(api, 'post').mockResolvedValue({ data: {} });
      await mlAPI.predict({ model_type: 'lstm', history: [1, 2, 3] });
      expect(spy).toHaveBeenCalledWith('/ml/predict/', { model_type: 'lstm', history: [1, 2, 3] });
      await mlAPI.predictAll({ history: [1, 2, 3] });
      expect(spy).toHaveBeenCalledWith('/ml/predict-all/', { history: [1, 2, 3] });
    });

    it('calls compareModels and comparisonList', async () => {
      const postSpy = vi.spyOn(api, 'post').mockResolvedValue({ data: {} });
      const getSpy = vi.spyOn(api, 'get').mockResolvedValue({ data: [] });
      await mlAPI.compareModels({ pattern: 'bitbrains_trace' });
      expect(postSpy).toHaveBeenCalledWith('/ml/compare-models/', { pattern: 'bitbrains_trace' });
      await mlAPI.comparisonList();
      expect(getSpy).toHaveBeenCalledWith('/ml/compare-models/');
    });

    it('calls runStatisticalValidation and getStatisticalValidation', async () => {
      const postSpy = vi.spyOn(api, 'post').mockResolvedValue({ data: {} });
      const getSpy = vi.spyOn(api, 'get').mockResolvedValue({ data: [] });
      await mlAPI.runStatisticalValidation({ n_vms: 5 });
      expect(postSpy).toHaveBeenCalledWith('/ml/statistical-validation/', { n_vms: 5 });
      await mlAPI.getStatisticalValidation();
      expect(getSpy).toHaveBeenCalledWith('/ml/statistical-validation/');
    });
  });

  describe('experiment results and dataset info', () => {
    it('calls experimentResults and builds figure URLs', async () => {
      const spy = vi.spyOn(api, 'get').mockResolvedValue({ data: {} });
      await mlAPI.experimentResults();
      expect(spy).toHaveBeenCalledWith('/ml/experiment-results/');
      expect(mlAPI.figureUrl('fig_pareto.png')).toMatch(/\/ml\/experiment-results\/figures\/fig_pareto\.png\/$/);
    });

    it('calls datasetInfo', async () => {
      const spy = vi.spyOn(api, 'get').mockResolvedValue({ data: {} });
      await simulationAPI.datasetInfo();
      expect(spy).toHaveBeenCalledWith('/simulation/dataset-info/');
    });
  });

  describe('metricsAPI', () => {
    it('calls list with params and summary', async () => {
      const spy = vi.spyOn(api, 'get').mockResolvedValue({ data: {} });
      await metricsAPI.list({ type: 'reactive' });
      expect(spy).toHaveBeenCalledWith('/metrics/', { params: { type: 'reactive' } });
      await metricsAPI.summary();
      expect(spy).toHaveBeenCalledWith('/metrics/summary/');
    });
  });

  describe('evaluationAPI', () => {
    it('calls run, list, and comparison', async () => {
      const postSpy = vi.spyOn(api, 'post').mockResolvedValue({ data: {} });
      const getSpy = vi.spyOn(api, 'get').mockResolvedValue({ data: {} });

      await evaluationAPI.run({ pattern: 'bitbrains_trace', steps: 100 });
      expect(postSpy).toHaveBeenCalledWith('/evaluation/run/', { pattern: 'bitbrains_trace', steps: 100 });

      await evaluationAPI.list();
      expect(getSpy).toHaveBeenCalledWith('/evaluation/');

      await evaluationAPI.comparison('bitbrains_trace');
      expect(getSpy).toHaveBeenCalledWith('/evaluation/comparison/', { params: { pattern: 'bitbrains_trace' } });
    });
  });

  describe('anomalyAPI', () => {
    it('calls logs and summary', async () => {
      const spy = vi.spyOn(api, 'get').mockResolvedValue({ data: {} });
      await anomalyAPI.logs();
      expect(spy).toHaveBeenCalledWith('/anomaly/logs/');
      await anomalyAPI.summary();
      expect(spy).toHaveBeenCalledWith('/anomaly/summary/');
    });
  });

  describe('background jobs', () => {
    it('polls until the job completes', async () => {
      const start = vi.fn().mockResolvedValue({ data: { job_id: 7, job: { id: 7, status: 'queued' } } });
      const get = vi.spyOn(api, 'get')
        .mockResolvedValueOnce({ data: { id: 7, status: 'running', progress: 'half' } })
        .mockResolvedValueOnce({ data: { id: 7, status: 'completed', result: { ok: 1 } } });
      const updates = [];
      const job = await runJob(start, { intervalMs: 1, onUpdate: j => updates.push(j.status) });
      expect(job.result).toEqual({ ok: 1 });
      expect(get).toHaveBeenCalledWith('/jobs/7/');
      expect(updates).toEqual(['queued', 'running', 'completed']);
    });

    it('joins the running job on 409', async () => {
      const start = vi.fn().mockRejectedValue({ response: { status: 409, data: { job: { id: 3, status: 'running' } } } });
      vi.spyOn(api, 'get').mockResolvedValueOnce({ data: { id: 3, status: 'completed', result: {} } });
      const job = await runJob(start, { intervalMs: 1 });
      expect(job.id).toBe(3);
    });

    it('throws when the job fails', async () => {
      const start = vi.fn().mockResolvedValue({ data: { job_id: 4 } });
      vi.spyOn(api, 'get').mockResolvedValueOnce({ data: { id: 4, status: 'failed', error: 'boom\ntrace' } });
      await expect(runJob(start, { intervalMs: 1 })).rejects.toThrow('boom');
    });

    it('exposes jobs and health endpoints', async () => {
      const spy = vi.spyOn(api, 'get').mockResolvedValue({ data: {} });
      await jobsAPI.list({ status: 'running' });
      expect(spy).toHaveBeenCalledWith('/jobs/', { params: { status: 'running' } });
      await healthAPI.get();
      expect(spy).toHaveBeenCalledWith('/health/');
    });
  });
});
