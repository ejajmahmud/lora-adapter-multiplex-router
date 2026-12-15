"""Unit tests for lora_adapter_multiplex_router."""
import io
import json
import unittest
from contextlib import redirect_stdout

from lora_adapter_multiplex_router import (
    LoRARequest,
    LoraRouterError,
    RouterConfig,
    schedule_lora_requests,
)
from lora_adapter_multiplex_router.cli import main


class TestLoraAdapterMultiplexRouter(unittest.TestCase):
    def test_affinity_reduces_swaps_over_interleaved_fifo(self) -> None:
        cfg = RouterConfig(max_batch_size=4, hbm_adapter_slots=1, adapter_swap_overhead_ms=15.0)
        reqs = [
            LoRARequest("r1", "a", 0.0, 200, 50, 250.0),
            LoRARequest("r2", "b", 1.0, 200, 50, 250.0),
            LoRARequest("r3", "a", 2.0, 200, 50, 250.0),
            LoRARequest("r4", "b", 3.0, 200, 50, 250.0),
            LoRARequest("r5", "a", 4.0, 200, 50, 250.0),
            LoRARequest("r6", "b", 5.0, 200, 50, 250.0),
        ]
        report = schedule_lora_requests(reqs, cfg)
        self.assertLess(report.affinity_result.total_swaps, report.fifo_result.total_swaps)
        self.assertGreater(report.swaps_saved, 0)
        self.assertEqual(report.affinity_result.slo_attainment_rate, 1.0)

    def test_urgent_deadline_preempts_non_urgent_hbm_affinity(self) -> None:
        cfg = RouterConfig(
            max_batch_size=4,
            hbm_adapter_slots=1,
            adapter_swap_overhead_ms=10.0,
            slack_urgency_margin_ms=25.0,
        )
        reqs = [
            LoRARequest("warm-1", "a", 0.0, 100, 20, 500.0),
            LoRARequest("warm-2", "a", 15.0, 100, 20, 500.0),
            LoRARequest("urgent-b", "b", 15.0, 100, 20, 45.0),
        ]
        report = schedule_lora_requests(reqs, cfg)
        # Batch 0 runs warm-1 (adapter a, ends ~17 ms); batch 1 must pick urgent-b before warm-2
        self.assertEqual(report.affinity_result.batches[1].adapter_id, "b")
        self.assertEqual(report.affinity_result.slo_attainment_rate, 1.0)

    def test_validation_errors(self) -> None:
        with self.assertRaises(LoraRouterError):
            schedule_lora_requests([])
        with self.assertRaises(LoraRouterError):
            LoRARequest("bad", "a", 10.0, 100, 10, 5.0)
        with self.assertRaises(LoraRouterError):
            schedule_lora_requests(
                [
                    LoRARequest("dup", "a", 0.0, 100, 10, 50.0),
                    LoRARequest("dup", "b", 1.0, 100, 10, 50.0),
                ]
            )

    def test_cli_demo(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "ok")
        self.assertGreaterEqual(payload["report"]["swaps_saved"], 1)


if __name__ == "__main__":
    unittest.main()
