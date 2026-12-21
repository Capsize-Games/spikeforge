"""Local plasticity engine exposing Hebbian, STDP, and R-STDP rules."""

from typing import Any, Callable, Dict, Iterator, Optional

import torch

from spikeforge.memory.hebbian_synapse import HebbianSynapse
from spikeforge.memory.rstdp_synapse import RSTDPSynapse
from spikeforge.memory.stdp_synapse import STDPSynapse

LEARNING_RULES = ("hebbian", "stdp", "rstdp")


class LocalLearningEngine:
    """Run local synaptic plasticity without autograd or backpropagation.

    Yields per-step metric dicts shaped similarly to ``TrainingEngine`` so
    CLI scripts and dashboard panels can stream weight norms and rewards
    uniformly across ``hebbian``, ``stdp``, and ``rstdp``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        learning_rule: str = "rstdp",
        tau_pre: float = 20.0,
        tau_post: float = 20.0,
        tau_e: float = 100.0,
        a_plus: float = 0.01,
        a_minus: float = 0.012,
        lr: float = 1.0,
        w_min: float = 0.0,
        w_max: float = 1.0,
        seed: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        """Create the local-learning synapse for ``learning_rule``."""
        if learning_rule not in LEARNING_RULES:
            raise ValueError(
                f"unknown learning_rule {learning_rule!r}; "
                f"expected one of {LEARNING_RULES}"
            )
        if seed is not None:
            torch.manual_seed(seed)
        self.learning_rule = learning_rule
        self.in_features = in_features
        self.out_features = out_features
        self._device = device or torch.device("cpu")
        self.synapse: Any
        if learning_rule == "hebbian":
            self.synapse = HebbianSynapse(in_features, self._device)
            for _ in range(out_features):
                self.synapse.grow()
        elif learning_rule == "stdp":
            self.synapse = STDPSynapse(
                in_features,
                out_features,
                tau_pre=tau_pre,
                tau_post=tau_post,
                a_plus=a_plus,
                a_minus=a_minus,
                w_min=w_min,
                w_max=w_max,
                device=self._device,
            )
        else:
            self.synapse = RSTDPSynapse(
                in_features,
                out_features,
                tau_pre=tau_pre,
                tau_post=tau_post,
                tau_e=tau_e,
                a_plus=a_plus,
                a_minus=a_minus,
                lr=lr,
                w_min=w_min,
                w_max=w_max,
                device=self._device,
            )

    def step(
        self,
        pre_spikes: torch.Tensor,
        post_spikes: torch.Tensor,
        reward: float = 0.0,
        target_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Advance the selected plasticity rule by one timestep."""
        if self.learning_rule == "hebbian":
            idx = 0 if target_index is None else int(target_index)
            while self.synapse.out_features <= idx:
                self.synapse.grow()
            gain = float(reward) if reward != 0.0 else 1.0
            self.synapse.write(pre_spikes, idx, gain)
            weight = self.synapse.weight
        elif self.learning_rule == "stdp":
            self.synapse.step(pre_spikes, post_spikes)
            weight = self.synapse.weight
        else:
            self.synapse.step(pre_spikes, post_spikes, reward)
            weight = self.synapse.weight
        return {
            "learning_rule": self.learning_rule,
            "reward": float(reward),
            "weight_mean": float(weight.mean().item()),
            "weight_std": float(weight.std(unbiased=False).item()),
            "weight_max": float(weight.max().item()),
        }

    def train_stream(
        self,
        stream: Iterator[tuple[torch.Tensor, torch.Tensor, float]],
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Yield metrics for a ``(pre_spikes, post_spikes, reward)`` stream."""
        for step, (pre, post, reward) in enumerate(stream, start=1):
            if should_stop and should_stop():
                return
            metrics = self.step(pre, post, reward=reward)
            metrics["step"] = step
            yield metrics
