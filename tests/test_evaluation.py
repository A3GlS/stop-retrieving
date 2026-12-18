import numpy as np
import pytest

from stopret.evaluation import (
    frontier_auc,
    outcome,
    paired_bootstrap_vs_fixed,
    recall_at_budget,
    upper_hull,
)


@pytest.mark.parametrize("hop", [0, -1, 3])
def test_outcome_rejects_out_of_range_hops(hop):
    with pytest.raises(ValueError, match=rf"stops.*{hop}.*1.*2"):
        outcome(np.array([[False, True]]), np.array([hop]))


@pytest.mark.parametrize("stops", [np.array([1, 2]), np.array([[1]])])
def test_outcome_requires_one_stop_per_question(stops):
    with pytest.raises(ValueError, match="one stop per question"):
        outcome(np.array([[False, True]]), stops)


def test_outcome_rejects_fractional_stops():
    with pytest.raises(ValueError, match="integer"):
        outcome(np.array([[False, True]]), np.array([1.5]))


def test_outcome_uses_one_indexed_stops():
    sufficient = np.array([[False, True], [False, True]])
    assert outcome(sufficient, np.array([1, 2])) == (1.5, 0.5)


@pytest.mark.parametrize(
    "evaluate", [upper_hull, lambda points: recall_at_budget(points, 1),
                 lambda points: frontier_auc(points, 2)]
)
def test_frontier_helpers_reject_empty_points(evaluate):
    with pytest.raises(ValueError, match="points"):
        evaluate([])


@pytest.mark.parametrize("n_boot", [0, -1])
def test_bootstrap_requires_at_least_one_draw(n_boot):
    with pytest.raises(ValueError, match="n_boot"):
        paired_bootstrap_vs_fixed(lambda idx: np.ones_like(idx), np.array([[True]]), n_boot)


def test_one_bootstrap_draw_is_valid():
    result = paired_bootstrap_vs_fixed(lambda idx: np.ones_like(idx), np.array([[True]]), 1)
    assert result["diff"] == result["diff_lo"] == result["diff_hi"] == 0.0
