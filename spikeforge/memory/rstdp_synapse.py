"""Three-factor reward-modulated STDP synapse (R-STDP).

Extends pair-based STDP (:class:`~spikeforge.memory.stdp_synapse.STDPSynapse`)
with an exponentially-decaying synaptic eligibility trace and an external
scalar neuromodulator (reward / TD error). Spike timing marks *which* synapses
were recently causally or anti-causally active; weights change only when
:meth:`apply_reward` delivers a nonzero reward signal.
"""

from typing import Optional

import torch


class RSTDPSynapse:
    """Feedforward synapse updated by three-factor reward-modulated STDP."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        tau_pre: float = 20.0,
        tau_post: float = 20.0,
        tau_e: float = 100.0,
        a_plus: float = 0.01,
        a_minus: float = 0.012,
        lr: float = 1.0,
        w_min: float = 0.0,
        w_max: float = 1.0,
        device: Optional[torch.device] = None,
    ) -> None:
        """Initialise zero weights, spike traces, and eligibility traces."""
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive")
        if tau_pre <= 0.0 or tau_post <= 0.0 or tau_e <= 0.0:
            raise ValueError("tau_pre, tau_post, and tau_e must be positive")
        if w_min > w_max:
            raise ValueError("w_min must be <= w_max")
        self._device = device or torch.device("cpu")
        self.tau_pre = float(tau_pre)
        self.tau_post = float(tau_post)
        self.tau_e = float(tau_e)
        self.a_plus = float(a_plus)
        self.a_minus = float(a_minus)
        self.lr = float(lr)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self._weight = torch.zeros(
            in_features, out_features, device=self._device
        )
        self._pre_trace = torch.zeros(in_features, device=self._device)
        self._post_trace = torch.zeros(out_features, device=self._device)
        self._eligibility = torch.zeros(
            in_features, out_features, device=self._device
        )

    @property
    def weight(self) -> torch.Tensor:
        """Return the current synaptic weight matrix ``[in, out]``."""
        return self._weight

    @property
    def eligibility(self) -> torch.Tensor:
        """Return the current eligibility trace matrix ``[in, out]``."""
        return self._eligibility

    def set_weight(self, weight: torch.Tensor) -> None:
        """Overwrite the weight matrix ``[in, out]``."""
        if weight.shape != self._weight.shape:
            raise ValueError(
                f"expected weight shape {tuple(self._weight.shape)}, "
                f"got {tuple(weight.shape)}"
            )
        self._weight = weight.to(self._device).clone()

    def reset_traces(self) -> None:
        """Zero spike and eligibility traces without touching weights."""
        self._pre_trace.zero_()
        self._post_trace.zero_()
        self._eligibility.zero_()

    def step_eligibility(
        self, pre_spikes: torch.Tensor, post_spikes: torch.Tensor
    ) -> None:
        """Advance spike traces and accumulate the STDP eligibility trace.

        Traces decay first so spikes at the current step read the *prior*
        step's traces. Weights remain unchanged until :meth:`apply_reward`.
        """
        pre = pre_spikes.to(self._device)
        post = post_spikes.to(self._device)
        with torch.no_grad():
            decay_pre = torch.exp(torch.tensor(-1.0 / self.tau_pre))
            decay_post = torch.exp(torch.tensor(-1.0 / self.tau_post))
            decay_e = torch.exp(torch.tensor(-1.0 / self.tau_e))
            self._pre_trace = self._pre_trace * decay_pre
            self._post_trace = self._post_trace * decay_post
            self._eligibility = self._eligibility * decay_e

            potentiation = torch.outer(self._pre_trace, post)
            depression = torch.outer(pre, self._post_trace)
            self._eligibility += (
                self.a_plus * potentiation - self.a_minus * depression
            )

            self._pre_trace += pre
            self._post_trace += post

    def apply_reward(self, modulator: float) -> None:
        """Apply ``w <- clamp(w + lr * modulator * eligibility)``."""
        with torch.no_grad():
            self._weight += self.lr * float(modulator) * self._eligibility
            self._weight.clamp_(self.w_min, self.w_max)

    def step(
        self,
        pre_spikes: torch.Tensor,
        post_spikes: torch.Tensor,
        modulator: float,
    ) -> None:
        """Update eligibility traces and immediately apply ``modulator``."""
        self.step_eligibility(pre_spikes, post_spikes)
        self.apply_reward(modulator)

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        """Return the synaptic current ``spikes @ weight`` for one step."""
        return spikes.to(self._device) @ self._weight
