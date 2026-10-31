import unittest
from model.reactive_scheduler import ReactiveScheduler


class TestReactiveScheduler(unittest.TestCase):
    def setUp(self):
        self.scheduler = ReactiveScheduler(
            cpu_threshold=80.0,
            mem_threshold=80.0,
            net_threshold=85.0,
            scale_down_threshold=40.0,
            min_capacity=1,
            max_capacity=5,
            consec_up=2,
            consec_down=3,
        )

    def test_init_state(self):
        self.assertEqual(self.scheduler.capacity, 1)
        self.assertEqual(self.scheduler.last_trigger, "none")

    def test_scale_up_after_consecutive_overloads(self):
        # Step 1: overload on CPU (1 step) -> should hold capacity
        cap = self.scheduler.decide(current_load=50.0, cpu_pct=85.0, mem_pct=50.0, net_pct=50.0)
        self.assertEqual(cap, 1)
        self.assertEqual(self.scheduler.last_trigger, "cpu")

        # Step 2: overload again (2 consecutive steps) -> should scale up
        cap = self.scheduler.decide(current_load=50.0, cpu_pct=85.0, mem_pct=50.0, net_pct=50.0)
        self.assertEqual(cap, 2)

    def test_overload_single_step_no_scale_up(self):
        # Step 1: overload
        self.scheduler.decide(current_load=50.0, cpu_pct=85.0, mem_pct=50.0, net_pct=50.0)
        self.assertEqual(self.scheduler.capacity, 1)

        # Step 2: normal load -> resets counter
        self.scheduler.decide(current_load=30.0, cpu_pct=50.0, mem_pct=50.0, net_pct=50.0)
        self.assertEqual(self.scheduler.capacity, 1)

        # Step 3: overload again -> still at 1 step of consecutive overload
        cap = self.scheduler.decide(current_load=50.0, cpu_pct=85.0, mem_pct=50.0, net_pct=50.0)
        self.assertEqual(cap, 1)

    def test_scale_down_after_consecutive_low(self):
        # Start at higher capacity
        self.scheduler.capacity = 3

        # Consecutive low for 3 steps
        for step in range(2):
            cap = self.scheduler.decide(current_load=10.0, cpu_pct=20.0, mem_pct=20.0, net_pct=20.0)
            self.assertEqual(cap, 3)

        # 3rd consecutive low step triggers scale-in
        cap = self.scheduler.decide(current_load=10.0, cpu_pct=20.0, mem_pct=20.0, net_pct=20.0)
        self.assertEqual(cap, 2)
        self.assertEqual(self.scheduler.last_trigger, "scale_in")

    def test_min_and_max_capacity_limits(self):
        # At min_capacity, scaling in should not decrease below min
        self.scheduler.capacity = 1
        for _ in range(5):
            self.scheduler.decide(current_load=5.0, cpu_pct=10.0, mem_pct=10.0, net_pct=10.0)
        self.assertEqual(self.scheduler.capacity, 1)

        # At max_capacity, scaling up should not increase beyond max
        self.scheduler.capacity = 5
        for _ in range(4):
            self.scheduler.decide(current_load=90.0, cpu_pct=95.0, mem_pct=95.0, net_pct=95.0)
        self.assertEqual(self.scheduler.capacity, 5)

    def test_multi_resource_triggers(self):
        # Memory trigger
        self.scheduler.decide(current_load=30.0, cpu_pct=50.0, mem_pct=88.0, net_pct=50.0)
        self.assertEqual(self.scheduler.last_trigger, "memory")

        # Network trigger
        self.scheduler.decide(current_load=30.0, cpu_pct=50.0, mem_pct=50.0, net_pct=92.0)
        self.assertEqual(self.scheduler.last_trigger, "network")

        # Combined triggers
        self.scheduler.decide(current_load=30.0, cpu_pct=85.0, mem_pct=85.0, net_pct=50.0)
        self.assertEqual(self.scheduler.last_trigger, "cpu,memory")

    def test_reset(self):
        self.scheduler.capacity = 4
        self.scheduler._overload_counter = 2
        self.scheduler.reset()
        self.assertEqual(self.scheduler.capacity, 1)
        self.assertEqual(self.scheduler._overload_counter, 0)
        self.assertEqual(self.scheduler.last_trigger, "none")


if __name__ == "__main__":
    unittest.main()
