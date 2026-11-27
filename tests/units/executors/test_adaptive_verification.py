"""The AV budget and per-request lengths use different confidence vintages."""

from __future__ import annotations

import pytest

from executors.pytorch.adaptive import allocate_budget, choose_allocation


def test_stale_confidences_choose_total_and_current_confidences_choose_requests() -> None:
    chosen = choose_allocation([2, 2], [[0.9, 0.9], [0.2, 0.2]],
                               [[0.1, 0.1], [0.95, 0.95]], non_draft_tokens=2,
                               sampling_requests=2, draft_cost_ms=[1, 1, 1],
                               verify_cost_ms=[1, 1, 2, 2.1, 2.2, 5, 8], max_total_logits=6)
    assert chosen.budget == 2
    assert chosen.lengths == (0, 2)


def test_allocation_keeps_prefixes_at_ties_and_respects_capacity() -> None:
    assert allocate_budget([2, 1, 0], [[1.0, 1.0], [1.0], []], 2) == (2, 0, 0)
    assert allocate_budget([2, 1], [[float("nan"), 0.8], [0.9]], 2) == (1, 1)
    with pytest.raises(ValueError, match="capacity"):
        allocate_budget([3], [[0.5, 0.5]], 2)


def test_expensive_verification_can_choose_zero_and_logit_capacity_bounds_it() -> None:
    zero = choose_allocation([2], [[0.2, 0.2]], [[0.9, 0.9]], non_draft_tokens=1,
                             sampling_requests=1, draft_cost_ms=[1, 1],
                             verify_cost_ms=[1, 1, 9, 10], max_total_logits=3)
    assert (zero.budget, zero.lengths) == (0, (0,))
    full = choose_allocation([2], [[1.0, 1.0]], [[1.0, 1.0]], non_draft_tokens=1,
                             sampling_requests=1, draft_cost_ms=[1, 1],
                             verify_cost_ms=[1, 1, 1, 1], max_total_logits=2)
    assert (full.budget, full.lengths) == (1, (1,))
