#!/usr/bin/env python3
"""Deterministic three-factor R-STDP contextual bandit benchmark.

Demonstrates reward-modulated STDP (``RSTDPSynapse``) learning a 4-context
to 4-action mapping from pure spike timing and a scalar reward signal (+1 for
matching action, -1 otherwise), without backpropagation or an optimizer.
Compares final held-out accuracy against a uniform random baseline (25%).
"""

from __future__ import annotations

import json

import torch

from spikeforge.memory import RSTDPSynapse


def run_benchmark(
    episodes: int = 160,
    steps_per_episode: int = 8,
    seed: int = 0,
) -> dict[str, object]:
    """Train and evaluate ``RSTDPSynapse`` on a 4-context spike bandit."""
    gen = torch.Generator().manual_seed(seed)
    n_ctx = 4
    n_act = 4
    synapse = RSTDPSynapse(
        in_features=n_ctx,
        out_features=n_act,
        tau_pre=4.0,
        tau_post=4.0,
        tau_e=12.0,
        a_plus=0.18,
        a_minus=0.04,
        lr=0.45,
        w_min=0.0,
        w_max=1.5,
    )
    init_w = torch.full((n_ctx, n_act), 0.3)
    init_w += 0.05 * torch.rand((n_ctx, n_act), generator=gen)
    synapse.set_weight(init_w)

    # Target permutation: context c -> action (c + 1) % 4.
    def target_action(ctx: int) -> int:
        return (ctx + 1) % n_act

    rewards: list[float] = []
    for _ in range(episodes):
        ctx = int(torch.randint(0, n_ctx, (1,), generator=gen).item())
        synapse.reset_traces()
        pre = torch.zeros(n_ctx)
        pre[ctx] = 1.0
        # Step 1: presynaptic context spike arrives.
        synapse.step_eligibility(pre, torch.zeros(n_act))
        # Choose action by noisy winner-take-all on synaptic current.
        currents = synapse.forward(pre)
        noise = 0.08 * torch.randn(n_act, generator=gen)
        action = int(torch.argmax(currents + noise).item())
        post = torch.zeros(n_act)
        post[action] = 1.0
        # Steps 2..T: chosen action fires after context (causal pair).
        for _ in range(max(1, steps_per_episode - 1)):
            synapse.step_eligibility(torch.zeros(n_ctx), post)
            post = torch.zeros(n_act)
        reward = 1.0 if action == target_action(ctx) else -1.0
        synapse.apply_reward(reward)
        rewards.append(reward)

    # Deterministic greedy evaluation over all contexts.
    correct = 0
    for ctx in range(n_ctx):
        pre = torch.zeros(n_ctx)
        pre[ctx] = 1.0
        pred = int(torch.argmax(synapse.forward(pre)).item())
        if pred == target_action(ctx):
            correct += 1

    eval_acc = correct / n_ctx
    early_win = sum(1 for r in rewards[:40] if r > 0) / 40.0
    late_win = sum(1 for r in rewards[-40:] if r > 0) / 40.0
    return {
        "seed": seed,
        "episodes": episodes,
        "random_baseline": 1.0 / n_act,
        "early_win_rate": round(early_win, 4),
        "late_win_rate": round(late_win, 4),
        "eval_accuracy": round(eval_acc, 4),
        "passed": bool(eval_acc == 1.0 and late_win > early_win),
    }


def main() -> int:
    """Run the R-STDP benchmark and print JSON results."""
    result = run_benchmark()
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
