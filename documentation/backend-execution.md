# Backend execution (WS-B)

Capability *declaration* becomes executable *deployment*.

### Substitution executor

[`targets/rewrite.py`](../spikeforge_targets/rewrite.py:1) applies a target's
**declared** substitutions to produce a target-ready graph and reports what
changed ([`rewrite_report.py`](../spikeforge_targets/rewrite_report.py:1)):
`applied`, `skipped`, `unfixable`. Two rules ship — `IF`→`beta=0` `LIF` for
`norse` and `AvgPool2d`→`SumPool2d`+`Scale` for `lava_loihi2`. An unfixable
primitive is named, never dropped, and a post-rewrite **drift check** quantifies
any residual.

### Real backends: reference, norse (lava_loihi2 and spinnaker2 are spec-only)

[`targets/backends.compile_run()`](../spikeforge_targets/backends/__init__.py:137)
is the single entry point. It rewrites, optionally quantizes, gates on the
backend's availability, then compiles, runs, and compares the result to the
reference interpreter — returning a `BackendResult` whose `status` is `ok`,
`unavailable`, `error`, or `spec_only`. Nothing raises and nothing is faked.

| Backend | Extra | Behavior |
|---|---|---|
| `reference` | — | In-process NIR interpreter; always available |
| `norse` | `norse` | Pure-PyTorch simulator; runs when the extra is installed |
| `speck` / `xylo` | `speck` / `xylo` | Sinabs/Rockpool software simulators; run when the extra is installed |
| `lava_loihi2` | `lava` | Spec-only; no verified live SDK execution adapter shipped yet, never runs |
| `spinnaker2` | `spinnaker2` | Spec-only; no verified live SDK execution adapter shipped yet, never runs |

An absent SDK yields `status: "unavailable"` with a note naming the extra.
A spec-only backend yields `status: "spec_only"` (after graph-readiness
errors, which keep their named `error`), and direct `compile`/`run` raise
`SpecOnlyBackendError`. The shared lowering preserves `Affine` biases and
refuses `Conv2d` for the vendor simulators with `UnsupportedNodeError`.
SDK imports are confined to
[`backends/api/`](../spikeforge_targets/backends/api/__init__.py:1).

### `deploy` / `rewrite` / `run`

```bash
spikeforge-verify deploy  --topology conv_net --target reference   # capability view
spikeforge-verify rewrite --topology conv_net --target norse       # substitutions + drift
spikeforge-verify run     --topology conv_net --target reference   # compile + run + compare
```

The same commands are on `spikeforge-targets`. `deploy` exits `0` only when
`deployable`; `run` exits non-zero unless `status == "ok"` and the comparison
to the reference is within tolerance.

### WebSocket + client

A `deploy_run` action (`backend_run` reply) adds the *executed* view beside the
existing `deployment_report`. The
[`BackendRunPanel`](../client/src/components/BackendRunPanel.tsx:1) renders the
status, the rewrite report, the drift, and the reference comparison.
