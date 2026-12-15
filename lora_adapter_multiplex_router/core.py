"""Core HBM-cached adapter-affinity + EDF slack-aware micro-batch scheduler for multi-tenant LoRA."""
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


class LoraRouterError(ValueError):
    """Raised when router configuration or request parameters are invalid."""


@dataclass(frozen=True)
class RouterConfig:
    """Hardware and scheduling parameters for multi-tenant LoRA micro-batching."""

    max_batch_size: int = 8
    max_batch_tokens: int = 4096
    hbm_adapter_slots: int = 2
    adapter_swap_overhead_ms: float = 12.0
    base_batch_overhead_ms: float = 4.0
    per_token_ms: float = 0.025
    slack_urgency_margin_ms: float = 20.0

    def __post_init__(self) -> None:
        if self.max_batch_size <= 0 or self.max_batch_tokens <= 0:
            raise LoraRouterError("max_batch_size and max_batch_tokens must be positive.")
        if self.hbm_adapter_slots <= 0:
            raise LoraRouterError("hbm_adapter_slots must be >= 1.")
        if self.adapter_swap_overhead_ms < 0 or self.base_batch_overhead_ms < 0 or self.per_token_ms <= 0:
            raise LoraRouterError("Latency parameters must be valid non-negative/positive values.")


@dataclass(frozen=True)
class LoRARequest:
    """Single incoming inference request bound to a specific LoRA adapter."""

    request_id: str
    adapter_id: str
    arrival_ms: float
    prompt_tokens: int
    max_output_tokens: int
    slo_deadline_ms: float
    priority: int = 1

    def __post_init__(self) -> None:
        if not self.request_id or not self.adapter_id:
            raise LoraRouterError("request_id and adapter_id must be non-empty.")
        if self.arrival_ms < 0 or self.slo_deadline_ms <= self.arrival_ms:
            raise LoraRouterError(f"Request '{self.request_id}' must have 0 <= arrival_ms < slo_deadline_ms.")
        if self.prompt_tokens <= 0 or self.max_output_tokens < 0:
            raise LoraRouterError(f"Request '{self.request_id}' token counts must be valid.")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.max_output_tokens


@dataclass(frozen=True)
class ScheduledBatch:
    """Executed micro-batch assigned to a single adapter affinity group."""

    batch_index: int
    adapter_id: str
    request_ids: Tuple[str, ...]
    total_tokens: int
    swap_occurred: bool
    start_ms: float
    end_ms: float
    slo_violations: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_index": self.batch_index,
            "adapter_id": self.adapter_id,
            "request_ids": list(self.request_ids),
            "total_tokens": self.total_tokens,
            "swap_occurred": self.swap_occurred,
            "start_ms": round(self.start_ms, 3),
            "end_ms": round(self.end_ms, 3),
            "slo_violations": self.slo_violations,
        }


@dataclass(frozen=True)
class ScheduleMetrics:
    """Aggregate execution statistics for a scheduling policy."""

    policy_name: str
    total_requests: int
    total_batches: int
    total_swaps: int
    total_swap_overhead_ms: float
    slo_met_count: int
    slo_attainment_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    batches: Tuple[ScheduledBatch, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "total_requests": self.total_requests,
            "total_batches": self.total_batches,
            "total_swaps": self.total_swaps,
            "total_swap_overhead_ms": round(self.total_swap_overhead_ms, 3),
            "slo_met_count": self.slo_met_count,
            "slo_attainment_rate": round(self.slo_attainment_rate, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 3),
            "p95_latency_ms": round(self.p95_latency_ms, 3),
            "batches": [b.to_dict() for b in self.batches],
        }


@dataclass(frozen=True)
class MultiplexComparisonReport:
    """Side-by-side comparison of affinity+EDF multiplex routing vs FIFO baseline."""

    affinity_result: ScheduleMetrics
    fifo_result: ScheduleMetrics
    swaps_saved: int
    swap_overhead_saved_ms: float
    slo_attainment_delta: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "affinity_result": self.affinity_result.to_dict(),
            "fifo_result": self.fifo_result.to_dict(),
            "swaps_saved": self.swaps_saved,
            "swap_overhead_saved_ms": round(self.swap_overhead_saved_ms, 3),
            "slo_attainment_delta": round(self.slo_attainment_delta, 4),
        }


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def _estimate_batch_exec_ms(batch_reqs: Sequence[LoRARequest], cfg: RouterConfig, swap: bool) -> float:
    tokens = sum(r.total_tokens for r in batch_reqs)
    swap_ms = cfg.adapter_swap_overhead_ms if swap else 0.0
    return swap_ms + cfg.base_batch_overhead_ms + (tokens * cfg.per_token_ms)


def _pack_adapter_batch(
    adapter_reqs: Sequence[LoRARequest],
    cfg: RouterConfig,
) -> List[LoRARequest]:
    """Pack earliest-deadline requests for one adapter within batch size & token limits."""
    ordered = sorted(adapter_reqs, key=lambda r: (r.slo_deadline_ms, -r.priority, r.arrival_ms, r.request_id))
    batch: List[LoRARequest] = []
    tokens = 0
    for req in ordered:
        if len(batch) >= cfg.max_batch_size:
            break
        if batch and (tokens + req.total_tokens > cfg.max_batch_tokens):
            continue
        batch.append(req)
        tokens += req.total_tokens
    return batch


def _simulate_policy(
    requests: Sequence[LoRARequest],
    cfg: RouterConfig,
    policy: str,
) -> ScheduleMetrics:
    pending = sorted(requests, key=lambda r: (r.arrival_ms, r.request_id))
    idx = 0
    n = len(pending)
    ready: List[LoRARequest] = []
    hbm_lru: List[str] = []  # Most recently used at end
    now_ms = 0.0
    batches: List[ScheduledBatch] = []
    latencies: List[float] = []
    slo_met = 0
    total_swaps = 0

    while idx < n or ready:
        if not ready and idx < n:
            now_ms = max(now_ms, pending[idx].arrival_ms)
        while idx < n and pending[idx].arrival_ms <= now_ms:
            ready.append(pending[idx])
            idx += 1

        if policy == "fifo":
            ready.sort(key=lambda r: (r.arrival_ms, r.request_id))
            head_adapter = ready[0].adapter_id
            chosen_batch: List[LoRARequest] = []
            tokens = 0
            for req in ready:
                if req.adapter_id != head_adapter or len(chosen_batch) >= cfg.max_batch_size:
                    break
                if chosen_batch and (tokens + req.total_tokens > cfg.max_batch_tokens):
                    break
                chosen_batch.append(req)
                tokens += req.total_tokens
        else:
            # Group ready requests by adapter
            groups: Dict[str, List[LoRARequest]] = {}
            for req in ready:
                groups.setdefault(req.adapter_id, []).append(req)

            best_adapter = ""
            best_score: Optional[Tuple[int, int, float, float]] = None
            best_batch: List[LoRARequest] = []

            for adapter_id, grp in groups.items():
                cand_batch = _pack_adapter_batch(grp, cfg)
                in_hbm = adapter_id in hbm_lru
                est_dur = _estimate_batch_exec_ms(cand_batch, cfg, swap=not in_hbm)
                min_slack = min(r.slo_deadline_ms - (now_ms + est_dur) for r in cand_batch)
                urgent = 1 if min_slack <= cfg.slack_urgency_margin_ms else 0
                hbm_bonus = 1 if in_hbm else 0
                # Tuple ranking: urgent deadlines first, then zero-swap HBM hit, larger batch, tighter slack
                score = (
                    urgent,
                    hbm_bonus if urgent == 0 else (1 if in_hbm else 0),
                    float(len(cand_batch)) if urgent == 0 else -min_slack,
                    -min_slack,
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_adapter = adapter_id
                    best_batch = cand_batch

            chosen_batch = best_batch
            head_adapter = best_adapter

        swap_occurred = head_adapter not in hbm_lru
        if swap_occurred:
            total_swaps += 1
            if len(hbm_lru) >= cfg.hbm_adapter_slots:
                hbm_lru.pop(0)
            hbm_lru.append(head_adapter)
        else:
            hbm_lru.remove(head_adapter)
            hbm_lru.append(head_adapter)

        exec_ms = _estimate_batch_exec_ms(chosen_batch, cfg, swap=swap_occurred)
        start_ms = now_ms
        end_ms = now_ms + exec_ms
        now_ms = end_ms

        chosen_ids = {r.request_id for r in chosen_batch}
        ready = [r for r in ready if r.request_id not in chosen_ids]

        violations = 0
        for req in chosen_batch:
            lat = end_ms - req.arrival_ms
            latencies.append(lat)
            if end_ms <= req.slo_deadline_ms:
                slo_met += 1
            else:
                violations += 1

        batches.append(
            ScheduledBatch(
                batch_index=len(batches),
                adapter_id=head_adapter,
                request_ids=tuple(r.request_id for r in chosen_batch),
                total_tokens=sum(r.total_tokens for r in chosen_batch),
                swap_occurred=swap_occurred,
                start_ms=start_ms,
                end_ms=end_ms,
                slo_violations=violations,
            )
        )

    total_reqs = len(requests)
    avg_lat = (sum(latencies) / total_reqs) if total_reqs else 0.0
    slo_rate = (slo_met / total_reqs) if total_reqs else 1.0
    return ScheduleMetrics(
        policy_name=policy,
        total_requests=total_reqs,
        total_batches=len(batches),
        total_swaps=total_swaps,
        total_swap_overhead_ms=total_swaps * cfg.adapter_swap_overhead_ms,
        slo_met_count=slo_met,
        slo_attainment_rate=slo_rate,
        avg_latency_ms=avg_lat,
        p95_latency_ms=_percentile(latencies, 0.95),
        batches=tuple(batches),
    )


def schedule_lora_requests(
    requests: Sequence[LoRARequest],
    config: Optional[RouterConfig] = None,
) -> MultiplexComparisonReport:
    """Schedule multi-tenant LoRA requests with affinity+EDF routing and compare to FIFO."""
    if not requests:
        raise LoraRouterError("requests must not be empty.")
    seen_ids = set()
    for req in requests:
        if req.request_id in seen_ids:
            raise LoraRouterError(f"Duplicate request_id '{req.request_id}'.")
        seen_ids.add(req.request_id)

    cfg = config or RouterConfig()
    affinity = _simulate_policy(requests, cfg, policy="affinity_edf")
    fifo = _simulate_policy(requests, cfg, policy="fifo")

    return MultiplexComparisonReport(
        affinity_result=affinity,
        fifo_result=fifo,
        swaps_saved=fifo.total_swaps - affinity.total_swaps,
        swap_overhead_saved_ms=fifo.total_swap_overhead_ms - affinity.total_swap_overhead_ms,
        slo_attainment_delta=affinity.slo_attainment_rate - fifo.slo_attainment_rate,
    )
