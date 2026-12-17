"""MASKILLS_TEST_EVAL selects the test passes of a training run (run_main.sh --actor gemini)."""

from types import SimpleNamespace

import pytest

from maskills.trainer.monte_carlo import baseline_has_test, is_test_iteration

CONFIG = SimpleNamespace(num_iterations=5, eval_test_every_iter=True)


def _passes(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv("MASKILLS_TEST_EVAL", raising=False)
    else:
        monkeypatch.setenv("MASKILLS_TEST_EVAL", mode)
    return baseline_has_test(), [i for i in range(1, 6) if is_test_iteration(CONFIG, i)]


def test_unset_keeps_the_config_cadence(monkeypatch):
    assert _passes(monkeypatch, None) == (True, [1, 2, 3, 4, 5])
    final_only = SimpleNamespace(num_iterations=5, eval_test_every_iter=False)
    assert [i for i in range(1, 6) if is_test_iteration(final_only, i)] == [5]


@pytest.mark.parametrize("mode, expected", [
    ("first_last", (True, [5])),
    ("final", (False, [5])),
    ("none", (False, [])),
])
def test_modes(monkeypatch, mode, expected):
    assert _passes(monkeypatch, mode) == expected


def test_unknown_mode_is_an_error(monkeypatch):
    monkeypatch.setenv("MASKILLS_TEST_EVAL", "sometimes")
    with pytest.raises(ValueError, match="MASKILLS_TEST_EVAL"):
        is_test_iteration(CONFIG, 1)
