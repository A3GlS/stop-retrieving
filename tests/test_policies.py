import numpy as np
import pytest

from stopret.policies import stop_hops, stop_hops_giveup


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_stop_hops_rejects_nonfinite_scores_and_threshold(bad):
    with pytest.raises(ValueError, match="scores.*finite"):
        stop_hops(np.array([[bad, 0.1]]), 0.5)
    with pytest.raises(ValueError, match="tau.*finite"):
        stop_hops(np.array([[0.1, 0.1]]), bad)


@pytest.mark.parametrize("name", ["p_now", "p_ever", "tau", "rho"])
def test_giveup_rejects_nonfinite_arguments(name):
    args = dict(p_now=np.array([[0.1, 0.8]]), p_ever=np.array([[0.8, 0.8]]),
                tau=0.5, rho=0.1)
    args[name] = np.full((1, 2), np.nan) if name.startswith("p_") else np.inf
    with pytest.raises(ValueError, match=rf"{name}.*finite"):
        stop_hops_giveup(**args)
