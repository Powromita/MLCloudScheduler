import unittest
import pandas as pd
from model.metrics_collector import MetricsCollector, StepRecord, CAPACITY_PER_UNIT


class TestMetricsCollector(unittest.TestCase):
    def test_step_record_dataclass(self):
        record = StepRecord(
            time_step=1,
            workload=50.0,
            cpu_usage=65.0,
            memory_usage=55.0,
            network_io=45.0,
            disk_io=35.0,
            capacity=6,
            overload_cpu=False,
            overload_memory=False,
            overload_network=False,
            overload_disk=False,
            overload_any=False,
            action="hold",
            trigger_resource="none",
            scheduler_type="reactive",
            cost=6.0,
        )
        self.assertEqual(record.time_step, 1)
        self.assertEqual(record.action, "hold")
        self.assertEqual(record.cost, 6.0)

    def test_record_actions_and_overloads(self):
        collector = MetricsCollector(
            overload_threshold_cpu=80.0,
            overload_threshold_memory=80.0,
            overload_threshold_network=85.0,
            cost_per_unit=1.5,
            scheduler_type="predictive",
        )

        # Step 0: Initial record -> action should be hold
        collector.record(
            time_step=0,
            workload=40.0,
            capacity=5,
            cpu_usage=50.0,
            memory_usage=45.0,
            network_io=40.0,
            trigger_resource="none",
        )
        self.assertEqual(len(collector._records), 1)
        self.assertEqual(collector._records[0].action, "hold")
        self.assertFalse(collector._records[0].overload_any)
        self.assertEqual(collector._records[0].cost, 5 * 1.5)

        # Step 1: Scale up with CPU overload
        collector.record(
            time_step=1,
            workload=85.0,
            capacity=7,
            cpu_usage=85.0,
            memory_usage=70.0,
            network_io=60.0,
            trigger_resource="cpu",
        )
        self.assertEqual(collector._records[1].action, "scale_up")
        self.assertTrue(collector._records[1].overload_cpu)
        self.assertTrue(collector._records[1].overload_any)
        self.assertEqual(collector._records[1].trigger_resource, "cpu")

        # Step 2: Scale down with memory overload test
        collector.record(
            time_step=2,
            workload=30.0,
            capacity=4,
            cpu_usage=40.0,
            memory_usage=82.0,
            network_io=50.0,
            trigger_resource="memory",
        )
        self.assertEqual(collector._records[2].action, "scale_down")
        self.assertTrue(collector._records[2].overload_memory)
        self.assertTrue(collector._records[2].overload_any)

        # Step 3: Hold with network overload test
        collector.record(
            time_step=3,
            workload=30.0,
            capacity=4,
            cpu_usage=40.0,
            memory_usage=40.0,
            network_io=88.0,
            trigger_resource="network",
        )
        self.assertEqual(collector._records[3].action, "hold")
        self.assertTrue(collector._records[3].overload_network)
        self.assertTrue(collector._records[3].overload_any)

    def test_summary_and_dataframe(self):
        collector = MetricsCollector(scheduler_type="reactive")
        for t in range(10):
            collector.record(
                time_step=t,
                workload=20.0 + t * 5,
                capacity=3 + (1 if t > 5 else 0),
                cpu_usage=50.0 + t * 4,
                memory_usage=40.0,
                network_io=30.0,
            )

        df = collector.to_dataframe()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 10)
        self.assertIn("cpu_usage", df.columns)

        summary = collector.summary()
        self.assertEqual(summary["total_steps"], 10)
        self.assertEqual(summary["scheduler_type"], "reactive")
        self.assertIn("overload_events", summary)
        self.assertIn("avg_cpu", summary)
        self.assertIn("avg_capacity", summary)
        self.assertIn("total_cost", summary)
        self.assertIn("scale_up_count", summary)
        self.assertIn("scale_down_count", summary)

    def test_reset_and_empty_summary(self):
        collector = MetricsCollector(scheduler_type="reactive")
        empty_summary = collector.summary()
        self.assertEqual(empty_summary["total_steps"], 0)

        collector.record(time_step=0, workload=10, capacity=2, cpu_usage=20)
        self.assertEqual(len(collector._records), 1)
        collector.reset()
        self.assertEqual(len(collector._records), 0)
        self.assertIsNone(collector._prev_capacity)


if __name__ == "__main__":
    unittest.main()
