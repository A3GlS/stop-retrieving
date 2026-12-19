"""Regression coverage for question-grouped cross-validation."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from stopret import models


@pytest.fixture
def hop_table():
    return pd.DataFrame(
        [(question, hop) for question in range(6) for hop in range(1, 4)],
        columns=["question", "hop"],
    )


def test_cross_val_predict_keeps_question_hops_together(monkeypatch, hop_table):
    held_out = []

    def fake_fit_predict(train, test, *_args, **_kwargs):
        train_questions = set(train["question"])
        test_questions = set(test["question"])
        assert train_questions.isdisjoint(test_questions)
        assert train_questions | test_questions == set(hop_table["question"])

        for frame in (train, test):
            for _, rows in frame.groupby("question"):
                assert sorted(rows["hop"]) == [1, 2, 3]

        held_out.extend(test_questions)
        # Tie each fake probability to its source row so order bugs are visible.
        return (test.index.to_numpy() + 1) / (len(hop_table) + 1)

    monkeypatch.setattr(models, "fit_predict", fake_fit_predict)

    result = models.cross_val_predict(hop_table, max_hops=3, kind="logreg",
                                      n_splits=3, seed=17)

    assert Counter(held_out) == Counter(hop_table["question"].unique())
    np.testing.assert_array_equal(
        result, (hop_table.index.to_numpy() + 1) / (len(hop_table) + 1)
    )


def test_cross_val_predict_rejects_more_folds_than_questions(monkeypatch, hop_table):
    def unexpected_fit(*_args, **_kwargs):
        pytest.fail("invalid fold count must fail before any model fit")

    monkeypatch.setattr(models, "fit_predict", unexpected_fit)

    with pytest.raises(ValueError, match=r"n_splits=7.*n_samples=6"):
        models.cross_val_predict(hop_table, max_hops=3, kind="logreg", n_splits=7)
