"""Tests for three-factor R-STDP synapse, engine, and control example."""

import importlib.util
from pathlib import Path

import pytest
import torch

from spikeforge.memory import RSTDPSynapse
from spikeforge.training.local_learning_engine import LocalLearningEngine


def test_rstdp_zero_reward_leaves_weights_unchanged() -> None:
    """Eligibility accumulates without mutating weights when reward is 0."""
    syn = RSTDPSynapse(3, 2, tau_pre=2.0, tau_post=2.0, tau_e=5.0)
    syn.set_weight(torch.full((3, 2), 0.5))
    before = syn.weight.clone()

    syn.step(torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 0.0]), 0.0)
    syn.step(torch.tensor([0.0, 0.0, 0.0]), torch.tensor([1.0, 0.0]), 0.0)

    assert torch.equal(syn.weight, before)
    expected_e = 0.01 * torch.exp(torch.tensor(-0.5))
    assert torch.isclose(syn.eligibility[0, 0], expected_e, atol=1e-7)
    assert float(syn.eligibility[1:, :].abs().sum()) == 0.0


def test_rstdp_reward_sign_flips_weight_update() -> None:
    """Positive reward potentiates and negative reward depresses equally."""
    pos = RSTDPSynapse(2, 2, tau_pre=2.0, tau_post=2.0, tau_e=10.0, lr=0.5)
    neg = RSTDPSynapse(2, 2, tau_pre=2.0, tau_post=2.0, tau_e=10.0, lr=0.5)
    start = torch.full((2, 2), 0.5)
    pos.set_weight(start)
    neg.set_weight(start)

    pre = torch.tensor([1.0, 0.0])
    post = torch.tensor([0.0, 1.0])
    pos.step_eligibility(pre, torch.zeros(2))
    pos.step_eligibility(torch.zeros(2), post)
    pos.apply_reward(1.0)

    neg.step_eligibility(pre, torch.zeros(2))
    neg.step_eligibility(torch.zeros(2), post)
    neg.apply_reward(-1.0)

    assert pos.weight[0, 1] > 0.5
    assert neg.weight[0, 1] < 0.5
    assert torch.isclose(pos.weight[0, 1] - 0.5, 0.5 - neg.weight[0, 1])


def test_rstdp_eligibility_decays_exponentially() -> None:
    """Silent steps decay eligibility by ``exp(-1 / tau_e)`` each step."""
    syn = RSTDPSynapse(2, 2, tau_pre=2.0, tau_post=2.0, tau_e=4.0)
    syn.step_eligibility(torch.tensor([1.0, 0.0]), torch.zeros(2))
    syn.step_eligibility(torch.zeros(2), torch.tensor([1.0, 0.0]))
    e0 = syn.eligibility[0, 0].item()
    syn.step_eligibility(torch.zeros(2), torch.zeros(2))
    expected = e0 * float(torch.exp(torch.tensor(-1.0 / 4.0)).item())
    assert pytest.approx(expected, abs=1e-7) == syn.eligibility[0, 0].item()


def test_rstdp_rejects_invalid_params() -> None:
    """Non-positive sizes/taus and inverted weight bounds fail loudly."""
    with pytest.raises(ValueError):
        RSTDPSynapse(0, 2)
    with pytest.raises(ValueError):
        RSTDPSynapse(2, 2, tau_e=0.0)
    with pytest.raises(ValueError):
        RSTDPSynapse(2, 2, w_min=1.0, w_max=0.0)


def test_local_learning_engine_supports_all_rules() -> None:
    """Engine supports hebbian, stdp, and rstdp cleanly."""
    for rule in ("hebbian", "stdp", "rstdp"):
        eng = LocalLearningEngine(4, 3, learning_rule=rule, seed=0)
        out = eng.step(
            torch.tensor([1.0, 0.0, 1.0, 0.0]),
            torch.tensor([0.0, 1.0, 0.0]),
            reward=1.0,
            target_index=1,
        )
        assert out["learning_rule"] == rule
        assert "weight_mean" in out
    with pytest.raises(ValueError):
        LocalLearningEngine(4, 3, learning_rule="unknown")


def test_rstdp_control_benchmark_beats_random() -> None:
    """The deterministic bandit benchmark learns all 4 context mappings."""
    path = Path(__file__).resolve().parent.parent / "examples" / (
        "rstdp_control.py"
    )
    spec = importlib.util.spec_from_file_location("rstdp_control", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    result = mod.run_benchmark(episodes=160, seed=0)
    assert result["eval_accuracy"] == 1.0
    assert result["late_win_rate"] > result["early_win_rate"]
    assert result["passed"] is True
