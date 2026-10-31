"""Adaptive CNN-BiLSTM + GBR ensemble."""

import tempfile
import unittest

import numpy as np

from model.combined_model import CombinedForecaster


class _Offset:
    """Stub forecaster: predicts the last value plus a fixed offset (optionally from step `switch`)."""

    def __init__(self, offset, min_history=10, later_offset=None, switch=None):
        self.offset, self.later, self.switch = offset, later_offset, switch
        self.min_history = min_history

    def is_ready(self):
        return True

    def load(self, _d=None):
        return True

    def _off(self, t):
        if self.switch is not None and t >= self.switch:
            return self.later
        return self.offset

    def predict_batch(self, data, origins):
        data = np.asarray(data, dtype=float)
        return np.stack([np.repeat(data[t - 1:t] + self._off(t), 5, axis=0) for t in origins])

    def predict(self, history):
        return self.predict_batch(history, [len(history)])[0]


def flat(n=200, level=50.0):
    return np.full((n, 4), level)


def make(lstm, gbr):
    m = CombinedForecaster(lstm=lstm, gbr=gbr)
    m.fit(flat(120), flat(60), verbose=False)
    return m


class TestCombined(unittest.TestCase):
    def test_prior_favours_more_accurate_component(self):
        m = make(_Offset(1.0), _Offset(10.0))
        self.assertTrue(np.all(m.prior > 0.85))
        self.assertIn(m.power, (2.0, 4.0, 8.0, 16.0))

    def test_recent_errors_shift_weights(self):
        # LSTM is good until step 100, then bad; GBR is the opposite.
        lstm = _Offset(1.0, later_offset=20.0, switch=100)
        gbr = _Offset(20.0, later_offset=1.0, switch=100)
        m = make(lstm, gbr)
        m.prior = np.full(4, 0.9)                     # prior strongly favours LSTM
        data = flat(200)
        early, late = m.predict_batch(data, [90, 160])
        np.testing.assert_allclose(early, 51.0, atol=0.5)   # trusts LSTM
        np.testing.assert_allclose(late, 51.0, atol=0.5)    # switched to GBR

    def test_uses_only_observed_errors(self):
        # At the switch origin the new errors are not observed yet, so weights still follow the past.
        lstm = _Offset(1.0, later_offset=20.0, switch=100)
        gbr = _Offset(20.0, later_offset=1.0, switch=100)
        m = make(lstm, gbr)
        pred = m.predict_batch(flat(200), [100])[0]
        np.testing.assert_allclose(pred, 70.0, atol=0.5)    # 20-offset LSTM still trusted

    def test_predict_matches_predict_batch(self):
        rng = np.random.default_rng(0)
        data = np.clip(50 + np.cumsum(rng.normal(0, 2, (200, 4)), axis=0), 0, 100)
        m = make(_Offset(1.0), _Offset(-2.0))
        origins = [70, 120, 199]
        batch = m.predict_batch(data, origins)
        for i, t in enumerate(origins):
            np.testing.assert_allclose(m.predict(data[t - 64:t]), batch[i], atol=1e-9)

    def test_accepts_precomputed_component_forecasts(self):
        data = flat(150) + np.arange(150)[:, None] * 0.1
        m = make(_Offset(1.0), _Offset(3.0))
        origins = np.array([80, 90])
        lp, gp = m.lstm.predict_batch(data, origins), m.gbr.predict_batch(data, origins)
        np.testing.assert_allclose(m.predict_batch(data, origins, lstm_pred=lp, gbr_pred=gp),
                                   m.predict_batch(data, origins))

    def test_short_history_uses_prior(self):
        m = make(_Offset(1.0), _Offset(3.0))
        self.assertEqual(m._n_recent(8), 0)
        self.assertEqual(m.predict(flat(8)).shape, (5, 4))

    def test_save_load_round_trip(self):
        m = make(_Offset(1.0), _Offset(4.0))
        with tempfile.TemporaryDirectory() as d:
            m.save(d)
            other = CombinedForecaster(lstm=_Offset(1.0), gbr=_Offset(4.0))
            self.assertTrue(other.load(d))
            self.assertEqual(other.power, m.power)
            np.testing.assert_allclose(other.prior, m.prior, atol=1e-6)
            data = flat(100)
            np.testing.assert_allclose(other.predict(data), m.predict(data))

    def test_old_metadata_is_not_ready(self):
        import json, os
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "combined_meta.json"), "w") as fh:
                json.dump({"weights": {"lstm": {}, "arima": {}}}, fh)
            self.assertFalse(CombinedForecaster(lstm=_Offset(1.0), gbr=_Offset(1.0)).load(d))

    def test_untrained_raises(self):
        with self.assertRaises(RuntimeError):
            CombinedForecaster(lstm=_Offset(1.0), gbr=_Offset(1.0)).predict(flat(64))


if __name__ == "__main__":
    unittest.main()
