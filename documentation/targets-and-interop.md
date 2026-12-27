# Targets and interoperability (Phase 5)

Phase 5 turns an exported NIR graph into a *deployment story* and consumes
graphs from other frameworks. It adds a deployment-target registry, a
capability matrix, a per-target deployment report, and an external NIR
import/export surface with a round-trip fidelity guarantee. Every surface
(CLI, WebSocket, dashboard) renders from the same payload shapes.

### Target registry and availability model

[`spikeforge_targets/`](../spikeforge_targets/__init__.py:1) declares
what each target *can* run as a [`TargetSpec`](../spikeforge_targets/target_spec.py:10):
its kind, the pip `extra` that would install its SDK, the primitives it
supports, its substitutions, and its constraints (dtype, timestep, weight
`quantization`, and `activation_quantization`, which is `none` on every
shipped target because the vendors' state widths are not verified here).
The registry ships:

| Target | Kind | Extra | Notes |
|---|---|---|---|
| `reference` | reference | — | In-process NIR interpreter; always available |
| `lava_loihi2` | hardware | `lava` | Lava SDK path to Intel Loihi 2 (spec-only; no verified live SDK execution adapter shipped yet) |
| `spinnaker2` | hardware | `spinnaker2` | SpiNNaker2 digital hardware (spec-only; no verified live SDK execution adapter shipped yet) |
| `speck` | hardware | `speck` (`sinabs`) | SynSense Speck edge chip |
| `xylo` | hardware | `xylo` (`rockpool`) | SynSense Xylo LIF fabric |
| `norse` | simulator | `norse` | Norse PyTorch simulator |

SDKs are optional and are reported **honestly**. Availability is resolved on
demand through isolated probes
([`targets/probe.py`](../spikeforge_targets/probe.py:1) and
[`targets/backends/api/`](../spikeforge_targets/backends/api/__init__.py:1) — the
only modules that import a backend SDK; both import nothing at module load
time). A target whose SDK is absent is returned with `"available": false` and
named in the report notes; it is never hidden or silently treated as ready.
The `reference` target is always available, and `norse` gains an executable
backend when its extra is installed (see WS-B above). `lava_loihi2` and
`spinnaker2` are spec-only: their specs are declared (catalog constraints
carry `"execution": "spec_only"`), but no verified live SDK execution
adapter is shipped yet, so they report `available: false` and `spec_only`
status even when an SDK of the same name is installed.

### Capability matrix

[`classify(graph_or_spec, target)`](../spikeforge_targets/capability_matrix.py:13)
places every node of a graph in exactly one
[`CapabilityMatrix`](../spikeforge_targets/matrix_result.py:10) bucket:

- **supported** — the target runs the node's primitive natively.
- **substituted** — the target lacks the primitive but declares a replacement
  (for example Loihi 2 maps `AvgPool2d` to `SumPool2d`; Norse maps `IF` to a
  `beta=0` `LIF`). The record names the node, the primitive, and its
  substitute.
- **unsupported** — no native support and no declared substitute; the node
  name is reported explicitly.

The three buckets partition the node set, so a node is **never silently
dropped**.

### Deployment report and `deployable`

[`deployment_report(spec_or_graph, target)`](../spikeforge_targets/report.py:47)
returns JSON carrying the classified `nodes` (with per-bucket counts), the
target's `constraints`, an optional `validation` drift section, and
human-readable `notes`. `deployable` is true **only** when the target is
`available` and has zero unsupported nodes; a target with a missing SDK or a
gap is reported `deployable: false` rather than raising. The `deploy` CLI
command and the WebSocket `deployment_report` action emit the same payload.

### External NIR import/export and round-trip fidelity

[`spikeforge/nir_bridge/`](../spikeforge/nir_bridge/__init__.py:1)
grows a cross-library surface:

- [`save_graph`](../spikeforge/nir_bridge/serialization.py:52) /
  [`load_graph`](../spikeforge/nir_bridge/serialization.py:125) persist a
  graph in a version-stamped JSON envelope. Node semantics stay owned by
  `nir`'s own `to_dict`/`dict2NIRNode`; numpy values are tagged with dtype and
  shape, so a reload reconstructs the exact array rather than a rounded list.
- [`load_external`](../spikeforge/nir_bridge/ingest.py:21) /
  [`interpret_graph`](../spikeforge/nir_bridge/ingest.py:30) /
  [`interpret_file`](../spikeforge/nir_bridge/ingest.py:35) ingest a graph
  produced elsewhere and run it on the independent interpreter, which never
  touches snnTorch.
- [`roundtrip`](../spikeforge/nir_bridge/roundtrip.py:84) persists, reloads,
  and compares the reloaded interpretation against the in-memory export. The
  report is `identical: true` only when every spike and membrane trace and the
  readout match with zero maximum absolute error.

Failures are typed and named, never silent:
`GraphNotFoundError`, `MalformedGraphError`, `UnknownNodeKindError`, and
`UnsupportedNodeError` ([`errors.py`](../spikeforge/nir_bridge/errors.py:1)).

### CLI subcommands

The `verify` CLI gains four subcommands (all print JSON; they exit non-zero
on a negative result so they double as CI gates):

```bash
python -m spikeforge.cli.verify targets
python -m spikeforge.cli.verify deploy --topology conv_net --target reference
python -m spikeforge.cli.verify deploy --topology conv_net --target xylo
python -m spikeforge.cli.verify roundtrip --topology conv_net --out build/graph.json
python -m spikeforge.cli.verify ingest --file build/graph.json
python -m spikeforge.cli.verify test-deploy --topology fc_legacy
```

`targets` lists the registry with live availability; `deploy` classifies a
topology against a target and exits `0` only when `deployable` (its
`--activation-quantization <scheme>` flag makes the quantization drift check
simulate that activation/membrane scheme, see
[Implications and boundaries §3](implications-and-boundaries.md)); `roundtrip`
exits `0` only when the persisted graph is `identical`; `ingest` runs a saved
external graph and prints its traced nodes, or a typed error with a non-zero
exit. `ingest` reads the version-stamped JSON envelope written by
`roundtrip --out` (or `nir_bridge.save_graph`), **not** the node/edge summary
that `export --out` writes.

### Simulator-backed test-deploy matrix

[`test_deploy.run_matrix(graph, spikes)`](../spikeforge_targets/test_deploy.py:1)
runs one graph across **every** registered target and returns a
[`TestDeployMatrix`](../spikeforge_targets/test_deploy_result.py:60) with one
[`DeployCell`](../spikeforge_targets/test_deploy_result.py:25) per target. Each
cell carries the target's capability classification
([`classify`](../spikeforge_targets/capability_matrix.py:13)) plus its
deployment outcome: `status` (`ok`/`unavailable`/`error`/`spec_only`), the
execution `path` (e.g. a simulator path), a named `reason` when it did not
complete, and the reference `parity` comparison.

The matrix is deliberately honest, matching the availability model above:

- the `reference` cell always runs in-process and compares to itself;
- an SDK-backed simulator whose SDK is absent reports `available: false`,
  `status: "unavailable"`, and the enabling extra in its `reason`;
- a spec-only target (`lava_loihi2`, `spinnaker2`) reports
  `available: false` and `status: "spec_only"` with a reason naming the
  missing verified adapter, **never** a failure and never silently skipped;
- a declared-only simulator with no backend wired reports `unavailable` with a
  reason naming it, **never** a failure and never silently skipped;
- an available backend that refuses the graph reports `status: "error"` with
  the offending node and kind named.

Every catalog target has exactly one registered backend. Besides
`reference` and `norse`, the vendor simulators **Speck** (`sinabs`) and
**Xylo** (`rockpool`) are wired through isolated probes and backends: each
probes its SDK by a lazy import plus a minimal capability check, lowers a
linear chain with the shared lowering, and runs through an isolated SDK
touch-point that names its `path` (`speck_simulator`, `xylo_simulator`). A
present SDK yields `available: true` and `status: "ok"|"error"`; an absent
or unrecognised SDK yields `available: false` with a named reason.
`lava_loihi2` and `spinnaker2` are registered spec-only backends: they
never probe available and never run -- `compile_run` reports
`status: "spec_only"` and direct `compile`/`run` raise
`SpecOnlyBackendError`, because no verified live SDK execution adapter is
shipped for either target yet.

`ok` is true when the reference ran and no *available* backend errored, so a
missing optional SDK never fails the matrix. `estimate` is always `true` — at
the matrix level and on every cell: a simulator or emulator run is never a
device measurement, and hardware energy and latency stay declared estimates.

```bash
python -m spikeforge.cli.verify test-deploy --topology fc_legacy
python -m spikeforge.cli.verify test-deploy --topology fc_legacy --targets reference,norse
```

### WebSocket actions

Two read-only actions were added, with client types in
[`client/src/targetTypes.ts`](../client/src/targetTypes.ts:1):

| Action | Reply | Payload |
|---|---|---|
| `targets` | `target_list` | Availability-annotated target registry |
| `deployment_report` | `deployment_report` | Capability matrix, constraints, optional drift |

An unknown target or topology emits the existing `error` message. A report is
still produced when no sample is loaded — the drift section is simply omitted,
never fabricated.

### TargetsPanel

The dashboard renders a
[`TargetsPanel`](../client/src/components/TargetsPanel.tsx:19): it lists the
registry (kind, extra, availability), lets you select a target, and shows its
deployment report as supported/substituted/unsupported buckets, a constraint
table, and the optional drift table. A report is only shown when its target
matches the current selection, so a stale reply can never imply support for a
different target.

### Limitations

> **See also** [Implications and boundaries](implications-and-boundaries.md) for
> why each boundary below exists and what it implies for a user.

- **Availability, not capability.** The in-process `reference` target is
  always available. `norse`, `speck` (`sinabs==3.1.3`), and
  `xylo` (`rockpool[torch]==3.1.0`) have executable software-simulator backends
  when their optional extras are installed; without the SDK they report
  `available: false` and `run` returns `status: "unavailable"`. Note that
  `rockpool`'s `LIFNeuronTorch` uses subtractive reset while `sinabs`'s `LIF`
  uses zero reset (`MembraneReset`). The shared lowering preserves `Affine`
  biases (they are applied by the vendor dense consumers, never dropped) and
  refuses `Conv2d` for `speck`/`xylo` with `UnsupportedNodeError`; neither
  target declares `Conv2d` support. `lava_loihi2` and `spinnaker2` are
  spec-only: no verified live SDK execution adapter is shipped for either,
  so they report `status: "spec_only"` and never claim `available: true`,
  regardless of what is installed.
- **Substitutions are executed.** The declared mapping stays the source of
  truth; the rewrite executor (WS-B) applies it and reports a post-rewrite
  drift check.
- **No on-device measurement.** Every simulator backend sets `estimate: true`
  and names its simulator path (`norse_simulator`, `speck_simulator`,
  `xylo_simulator`). The spec-only targets produce no run at all. No physical
  neuromorphic chip or board is probed, so hardware timing and energy remain
  estimates.
- **Graph exchange uses NIR's node vocabulary.** Import/export round-trips a
  graph in this project's version-stamped JSON envelope, and `nirtorch`
  extraction of third-party PyTorch modules ships in WS-F.
