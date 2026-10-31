import unittest
from unittest.mock import MagicMock
import numpy as np
from model.predictive_scheduler import PredictiveScheduler


class TestPredictiveScheduler(unittest.TestCase):
    def setUp(self):
        self.scheduler = PredictiveScheduler(
            window_size=10,
            horizon=3,
            cpu_up_thresh=65.0,
            mem_up_thresh=65.0,
            net_up_thresh=70.0,
            scale_down_threshold=30.0,
            cooldown_steps=2,
            min_capacity=1,
            max_capacity=5,
        )

    def test_observe_and_history(self):
        self.scheduler.observe(load=50.0)
        self.assertEqual(len(self.scheduler._history), 1)
        obs = self.scheduler._history[0]
        # Should have cpu, mem, net, and disk
        self.assertEqual(len(obs), 4)

        # Explicit percentages
        self.scheduler.observe(load=50.0, cpu_pct=60.0, mem_pct=50.0, net_pct=40.0, disk_pct=30.0)
        self.assertEqual(self.scheduler._history[1], [60.0, 50.0, 40.0, 30.0])

    def test_not_enough_history_holds_capacity(self):
        # Window size is 10; fewer than 10 observations should hold capacity
        for _ in range(5):
            self.scheduler.observe(load=80.0, cpu_pct=90.0, mem_pct=90.0, net_pct=90.0)
            cap = self.scheduler.decide()
            self.assertEqual(cap, 1)

    def test_spike_fast_path_acceleration(self):
        # Provide history >= window_size (10) where last 4 steps have large acceleration
        self.scheduler._history = [
            [20.0, 10.0, 10.0],
            [20.0, 10.0, 10.0],
            [20.0, 10.0, 10.0],
            [20.0, 10.0, 10.0],
            [20.0, 10.0, 10.0],
            [20.0, 10.0, 10.0],
            [20.0, 10.0, 10.0],
            [25.0, 10.0, 10.0],
            [40.0, 10.0, 10.0],
            [70.0, 10.0, 10.0],
        ]
        cap = self.scheduler.decide()
        self.assertEqual(cap, 2)
        self.assertEqual(self.scheduler.last_trigger, "spike_fast_path")

    def test_fallback_scaling_up_and_down(self):
        # Mock model with is_ready=False to test fallback logic
        mock_unready = MagicMock()
        mock_unready.is_ready.return_value = False
        self.scheduler._model = mock_unready
        self.scheduler._load_model = lambda: None  # Prevent lazy-loading real model

        # Fill window_size observations with high values
        for _ in range(12):
            self.scheduler.observe(load=70.0, cpu_pct=75.0, mem_pct=50.0, net_pct=50.0)

        cap = self.scheduler.decide()
        self.assertEqual(cap, 2)
        self.assertEqual(self.scheduler.last_trigger, "threshold_fallback")

        # Now fill with low values (all < 30.0)
        self.scheduler._cooldown = 0
        for _ in range(12):
            self.scheduler.observe(load=10.0, cpu_pct=15.0, mem_pct=15.0, net_pct=15.0)

        cap = self.scheduler.decide()
        self.assertEqual(cap, 1)
        self.assertEqual(self.scheduler.last_trigger, "all_low_fallback")

    def test_anomaly_detector_threshold_lowering(self):
        mock_anomaly_det = MagicMock()
        mock_anomaly_det.detect.return_value = True
        self.scheduler._anomaly_det = mock_anomaly_det
        self.scheduler._load_anomaly_detector = lambda: None
        # Mock model as unready so fallback threshold logic is tested
        mock_unready = MagicMock()
        mock_unready.is_ready.return_value = False
        self.scheduler._model = mock_unready
        self.scheduler._load_model = lambda: None

        # Value of 60% is below default cpu_up_thresh (65%), but above lowered (65 * 0.9 = 58.5%)
        for _ in range(12):
            self.scheduler.observe(load=60.0, cpu_pct=60.0, mem_pct=50.0, net_pct=50.0)

        cap = self.scheduler.decide()
        self.assertEqual(cap, 2)

    def test_model_forecast_scaling(self):
        mock_model = MagicMock()
        mock_model.is_ready.return_value = True
        # Forecast 3 steps ahead with CPU exceeding threshold
        mock_model.predict.return_value = np.array([
            [50.0, 40.0, 30.0, 25.0],
            [60.0, 45.0, 35.0, 25.0],
            [75.0, 50.0, 40.0, 25.0],  # cpu 75 > 65
        ])
        self.scheduler._model = mock_model
        self.scheduler._load_model = lambda: None

        for _ in range(12):
            self.scheduler.observe(load=40.0, cpu_pct=40.0, mem_pct=40.0, net_pct=40.0)

        cap = self.scheduler.decide()
        self.assertEqual(cap, 2)
        self.assertIn("cpu_forecast", self.scheduler.last_trigger)

    def test_cooldown_enforcement(self):
        mock_unready = MagicMock()
        mock_unready.is_ready.return_value = False
        self.scheduler._model = mock_unready
        self.scheduler._load_model = lambda: None

        for _ in range(12):
            self.scheduler.observe(load=80.0, cpu_pct=85.0, mem_pct=85.0, net_pct=85.0)

        # Step 1: scale up
        cap = self.scheduler.decide()
        self.assertEqual(cap, 2)
        self.assertGreater(self.scheduler._cooldown, 0)

        # Step 2: in cooldown -> capacity should not change
        cap = self.scheduler.decide()
        self.assertEqual(cap, 2)

    def test_reset(self):
        self.scheduler.capacity = 4
        self.scheduler._history = [[50, 50, 50]]
        self.scheduler._cooldown = 2
        self.scheduler.reset()

        self.assertEqual(self.scheduler.capacity, 1)
        self.assertEqual(len(self.scheduler._history), 0)
        self.assertEqual(self.scheduler._cooldown, 0)
        self.assertEqual(self.scheduler.last_trigger, "none")


if __name__ == "__main__":
    unittest.main()
