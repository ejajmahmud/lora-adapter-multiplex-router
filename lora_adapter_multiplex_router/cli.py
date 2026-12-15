"""CLI entrypoint for lora-adapter-multiplex-router."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import LoRARequest, LoraRouterError, RouterConfig, schedule_lora_requests


DEMO_REQUESTS = [
    {"request_id": "req-1", "adapter_id": "sql-copilot", "arrival_ms": 0.0, "prompt_tokens": 240, "max_output_tokens": 80, "slo_deadline_ms": 150.0},
    {"request_id": "req-2", "adapter_id": "med-qa", "arrival_ms": 1.0, "prompt_tokens": 220, "max_output_tokens": 60, "slo_deadline_ms": 150.0},
    {"request_id": "req-3", "adapter_id": "sql-copilot", "arrival_ms": 2.0, "prompt_tokens": 260, "max_output_tokens": 80, "slo_deadline_ms": 155.0},
    {"request_id": "req-4", "adapter_id": "legal-sum", "arrival_ms": 3.0, "prompt_tokens": 280, "max_output_tokens": 60, "slo_deadline_ms": 75.0},
    {"request_id": "req-5", "adapter_id": "med-qa", "arrival_ms": 4.0, "prompt_tokens": 200, "max_output_tokens": 60, "slo_deadline_ms": 160.0},
    {"request_id": "req-6", "adapter_id": "sql-copilot", "arrival_ms": 5.0, "prompt_tokens": 210, "max_output_tokens": 70, "slo_deadline_ms": 165.0},
]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lora-adapter-multiplex-router",
        description="Schedule multi-tenant LoRA requests into affinity micro-batches under SLO deadlines.",
    )
    parser.add_argument("--requests-json", default=None, help="Path to JSON list of LoRA requests")
    parser.add_argument("--hbm-slots", type=int, default=1, help="Number of HBM resident LoRA slots")
    parser.add_argument("--swap-ms", type=float, default=14.0, help="Adapter swap overhead in milliseconds")
    parser.add_argument("--max-batch-size", type=int, default=4, help="Maximum requests per micro-batch")
    parser.add_argument("--demo", action="store_true", help="Run built-in multi-tenant LoRA routing demo")
    args = parser.parse_args(argv)

    raw = DEMO_REQUESTS
    if args.requests_json and not args.demo:
        raw = json.loads(Path(args.requests_json).read_text(encoding="utf-8"))

    try:
        cfg = RouterConfig(
            max_batch_size=args.max_batch_size,
            hbm_adapter_slots=args.hbm_slots,
            adapter_swap_overhead_ms=args.swap_ms,
        )
        reqs = [LoRARequest(**item) for item in raw]
        report = schedule_lora_requests(reqs, cfg)
        print(json.dumps({"status": "ok", "report": report.to_dict()}, indent=2))
        return 0
    except (LoraRouterError, TypeError, ValueError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
