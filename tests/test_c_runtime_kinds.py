"""C-runtime profile: all 17 kinds happy, unknown sad, malformed bad."""

from typing import Any, Dict, List, Tuple

import pytest

from spikeforge_targets.c_runtime import SUPPORTED, spec
from spikeforge_targets.c_runtime_errors import CRuntimeUnsupportedError
from spikeforge_targets.c_runtime_validate import (
    check_for_c_runtime,
    validate_for_c_runtime,
)

_Node = Dict[str, Any]

#: Conforming parameters for every non-endpoint kind in graph.h order.
HAPPY: Dict[str, Dict[str, Any]] = {
    "Conv2d": {
        "weight": [[[[1.0]]]],
        "bias": [0.5],
        "stride": [1, 1],
        "padding": [0, 0],
        "dilation": [1, 1],
        "groups": 1,
    },
    "Conv1d": {
        "weight": [[[1.0, 2.0]]],
        "bias": [0.5],
        "stride": 1,
        "padding": 0,
        "dilation": 1,
        "groups": 1,
    },
    "Affine": {"weight": [[1.0, 2.0]], "bias": [0.5]},
    "Linear": {"weight": [[1.0, 2.0]]},
    "Flatten": {"start_dim": 1, "end_dim": -1},
    "AvgPool2d": {"kernel_size": [2, 2], "stride": [2, 2], "padding": [0, 0]},
    "SumPool2d": {"kernel_size": [2, 2], "stride": [2, 2], "padding": [0, 0]},
    "LI": {"tau": 9.0, "r": 1.0, "v_leak": 0.0},
    "LIF": {
        "tau": 9.0,
        "r": 1.0,
        "v_leak": 0.0,
        "v_threshold": 1.0,
        "v_reset": 0.0,
    },
    "IF": {"r": 1.0, "v_threshold": 1.0, "v_reset": 0.0},
    "CubaLIF": {
        "tau_syn": 5.0,
        "tau_mem": 9.0,
        "r": 1.0,
        "v_leak": 0.0,
        "v_threshold": 1.0,
        "v_reset": 0.0,
        "w_in": 1.5,
    },
    "Threshold": {"threshold": 1.0},
    "Scale": {"scale": 2.0},
    "Delay": {"delay": 1.0},
    "ReLU": {},
}

EXPECTED_17 = frozenset(HAPPY) | {"Input", "Output"}


def _node(name: str, kind: str, params: _Node) -> _Node:
    """Return one summary node record."""
    return {"name": name, "kind": kind, "params": params}


def _chain(*nodes: _Node) -> Dict[str, Any]:
    """Return a summary chaining Input, ``nodes``, and Output."""
    chain = [_node("input", "Input", {})]
    chain.extend(nodes)
    chain.append(_node("output", "Output", {}))
    edges = [
        {"source": chain[i]["name"], "target": chain[i + 1]["name"]}
        for i in range(len(chain) - 1)
    ]
    return {"nodes": chain, "edges": edges}


def _pairs(report: Any) -> List[Tuple[str, str]]:
    """Return the ``(name, kind)`` pairs of a report's violations."""
    return [(item.name, item.kind) for item in report.unsupported]


def test_supported_is_exactly_the_17_c_kinds() -> None:
    """The profile pins graph.h's 17 kinds and the spec carries them."""
    assert SUPPORTED == EXPECTED_17
    assert len(SUPPORTED) == 17
    assert spec().supported == SUPPORTED


@pytest.mark.parametrize("kind", sorted(HAPPY))
def test_each_kind_accepts_conforming_params(kind: str) -> None:
    """Happy path: every middle kind validates clean in a chain."""
    summary = _chain(_node("mid", kind, dict(HAPPY[kind])))
    report = validate_for_c_runtime(summary)
    assert report.passed() is True, report.unsupported
    assert check_for_c_runtime(summary) is None


def test_minimal_chain_covers_input_and_output() -> None:
    """Happy path: the Input/Output endpoints alone pass."""
    assert validate_for_c_runtime(_chain()).passed() is True


def test_unknown_kind_is_reported_and_raises_typed() -> None:
    """Sad path: an unlisted kind fails by name, kind, and typed gate."""
    summary = _chain(_node("mystery", "Nope", {}))
    assert _pairs(validate_for_c_runtime(summary)) == [("mystery", "Nope")]
    with pytest.raises(CRuntimeUnsupportedError) as excinfo:
        check_for_c_runtime(summary)
    assert excinfo.value.names == ("mystery",)
    assert excinfo.value.kinds == ("Nope",)


def _bad(kind: str, params: _Node) -> List[Tuple[str, str]]:
    """Return the violation pairs for one malformed middle node."""
    return _pairs(validate_for_c_runtime(_chain(_node("mid", kind, params))))


@pytest.mark.parametrize(
    "kind,params",
    [
        ("Linear", {}),
        ("Linear", {"weight": [1.0, 2.0]}),
        ("Linear", {"weight": [[1.0], [2.0, 3.0]]}),
        ("Linear", {"weight": "dense"}),
        ("Conv1d", {"weight": [[1.0]]}),
        ("Conv1d", {**HAPPY["Conv1d"], "bias": [0.5, 0.5]}),
        ("Conv1d", {**HAPPY["Conv1d"], "stride": 0}),
        ("Conv1d", {**HAPPY["Conv1d"], "padding": -1}),
        ("Conv1d", {**HAPPY["Conv1d"], "dilation": 0}),
        ("Conv1d", {**HAPPY["Conv1d"], "groups": 2}),
        ("Conv1d", {**HAPPY["Conv1d"], "stride": "wide"}),
        ("LIF", {**HAPPY["LIF"], "tau": 0.0}),
        ("LIF", {**HAPPY["LIF"], "tau": -3.0}),
        ("LIF", {**HAPPY["LIF"], "tau": float("inf")}),
        ("LIF", {k: v for k, v in HAPPY["LIF"].items() if k != "v_threshold"}),
        ("LIF", {**HAPPY["LIF"], "v_reset": "zero"}),
        ("LIF", {**HAPPY["LIF"], "reset_mode": "banana"}),
        ("LIF", {**HAPPY["LIF"], "reset_mode": True}),
        ("IF", {"v_threshold": 1.0, "v_reset": 0.0}),
        ("IF", {**HAPPY["IF"], "r": None}),
        ("CubaLIF", {**HAPPY["CubaLIF"], "tau_syn": 0.0}),
        (
            "CubaLIF",
            {k: v for k, v in HAPPY["CubaLIF"].items() if k != "w_in"},
        ),
        ("CubaLIF", {**HAPPY["CubaLIF"], "tau_mem": "slow"}),
    ],
)
def test_malformed_params_are_rejected_by_name(
    kind: str, params: _Node
) -> None:
    """Bad path: missing/wrong-typed/out-of-range fields fail by node."""
    assert _bad(kind, params) == [("mid", kind)]


@pytest.mark.parametrize("mode", ["hard", "subtractive", 0, 1])
def test_lif_reset_modes_are_accepted(mode: Any) -> None:
    """Both C reset modes (string and binary spellings) load."""
    params = {**HAPPY["LIF"], "reset_mode": mode}
    assert validate_for_c_runtime(_chain(_node("mid", "LIF", params))).passed()


def test_quantized_envelopes_accepted_for_linear_and_conv1d() -> None:
    """int8 weight envelopes reach the C dequantizer for the new kinds."""
    env = {"data": [[1, 2]], "dtype": "int8", "scale": 0.5, "zero_point": 0}
    linear = _chain(_node("mid", "Linear", {"weight": env}))
    assert validate_for_c_runtime(linear).passed() is True
    conv = {**HAPPY["Conv1d"], "weight": {**env, "data": [[[1, 2]]]}}
    summary = _chain(_node("mid", "Conv1d", conv))
    assert validate_for_c_runtime(summary).passed() is True
    bad = {**env, "dtype": "float8"}
    summary = _chain(_node("mid", "Linear", {"weight": bad}))
    assert _pairs(validate_for_c_runtime(summary)) == [("mid", "Linear")]


@pytest.mark.parametrize(
    "target",
    [
        42,
        "graph",
        {"nodes": []},
        {"nodes": [], "edges": {}},
        {"nodes": "x", "edges": []},
        {"nodes": [42], "edges": []},
        {"nodes": [{"kind": "Input"}], "edges": []},
        {"nodes": [{"name": "in"}], "edges": []},
        {"nodes": [], "edges": [{"source": "a"}]},
    ],
)
def test_malformed_summaries_raise_value_error(target: Any) -> None:
    """Bad path: non-summary inputs fail fast instead of misreading."""
    with pytest.raises(ValueError):
        validate_for_c_runtime(target)
