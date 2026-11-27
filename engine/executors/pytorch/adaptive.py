# SPDX-License-Identifier: Apache-2.0
"""DSpark verification budgeting, following vLLM's confidence scheduling rule.

The total budget uses a previous step's host-visible confidence estimates while
the per-request allocation uses the current estimates. This module is free of
device calls; the caller owns asynchronous copies, cost profiling and compacting
the actual verification batch.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Allocation:
    budget: int
    lengths: tuple[int, ...]


def _survival(capacity: int, confidences: Sequence[float]) -> list[float]:
    if capacity < 0 or capacity > len(confidences):
        raise ValueError("draft capacity exceeds its confidence slots")
    probability = 1.0
    result: list[float] = []
    for confidence in confidences[:capacity]:
        # A broken estimate must not silently remove a draft that would
        # otherwise be verified. The target still checks any admitted token.
        safe = 1.0 if not math.isfinite(confidence) else min(1.0, max(0.0, confidence))
        probability *= safe
        result.append(probability)
    return result


def allocate_budget(capacities: Sequence[int], confidences: Sequence[Sequence[float]],
                    budget: int) -> tuple[int, ...]:
    """Choose the highest-survival slots, retaining a prefix of each request."""
    if len(capacities) != len(confidences):
        raise ValueError("one confidence row is needed per request")
    if budget < 0 or budget > sum(capacities):
        raise ValueError("draft budget exceeds scheduled capacity")
    scores = [(-p, row, step) for row, (cap, probs) in enumerate(zip(capacities, confidences, strict=True))
              for step, p in enumerate(_survival(cap, probs))]
    scores.sort()
    admitted = [0] * len(capacities)
    for _, row, step in scores[:budget]:
        if step != admitted[row]:
            raise AssertionError("survival ranking did not preserve a request prefix")
        admitted[row] += 1
    return tuple(admitted)


def choose_allocation(capacities: Sequence[int], stale_confidences: Sequence[Sequence[float]],
                      current_confidences: Sequence[Sequence[float]], *, non_draft_tokens: int,
                      sampling_requests: int, draft_cost_ms: Sequence[float], verify_cost_ms: Sequence[float],
                      max_total_logits: int) -> Allocation:
    """Maximize expected tokens per step millisecond, then assign the budget.

    Costs are profiled tables indexed by request count and target token count.
    ``non_draft_tokens`` already includes one target token for each decode row.
    ``max_total_logits`` limits the verifier's output capacity.
    """
    requests = len(capacities)
    if len(stale_confidences) != requests or len(current_confidences) != requests:
        raise ValueError("one confidence row is needed per request")
    if non_draft_tokens < 0 or not 0 <= sampling_requests <= requests:
        raise ValueError("invalid step sizes")
    if requests >= len(draft_cost_ms) or non_draft_tokens >= len(verify_cost_ms):
        raise ValueError("profiled cost tables do not cover this step")
    if max_total_logits < requests:
        raise ValueError("logit capacity cannot hold the bonus tokens")
    scores = sorted((p for cap, probs in zip(capacities, stale_confidences, strict=True)
                     for p in _survival(cap, probs)), reverse=True)
    limit = min(len(scores), max_total_logits - requests, len(verify_cost_ms) - non_draft_tokens - 1)
    draft_cost = draft_cost_ms[requests]
    best_budget, best_rate = 0, -math.inf
    expected = float(sampling_requests)
    for budget in range(limit + 1):
        if budget:
            expected += scores[budget - 1]
        cost = draft_cost + verify_cost_ms[non_draft_tokens + budget]
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError("profiled step cost must be positive and finite")
        rate = expected / cost
        if rate > best_rate:
            best_budget, best_rate = budget, rate
    return Allocation(best_budget, allocate_budget(capacities, current_confidences, best_budget))
