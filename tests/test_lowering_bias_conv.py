"""Lowering honesty: Affine biases preserved, Conv2d refused for vendors.

Fast unit tests over duck-typed fake nodes (class names are the NIR kind
names the lowering dispatches on), so no ``nir``/SDK install is needed
for the lowering, catalog, and probe assertions. The ``_weighted``
consumer test and the vendor-backend compile test skip without ``torch``.
"""

from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import pytest

from spikeforge_targets import probe
from spikeforge_targets.backends import lowering
from spikeforge_targets.backends.errors import UnsupportedNodeError
from spikeforge_targets.catalog import builtin_targets
from spikeforge_targets.registry import get_target


class Input:
    """Fake NIR Input node."""


class Output:
    """Fake NIR Output node."""


class Affine:
    """Fake NIR Affine node carrying weight and bias."""

    def __init__(self, weight: Any, bias: Any) -> None:
        """Store the fake node's parameters."""
        self.weight = weight
        self.bias = bias


class Linear:
    """Fake NIR Linear node: weight only, no bias attribute."""

    def __init__(self, weight: Any) -> None:
        """Store the fake node's weight."""
        self.weight = weight


class LIF:
    """Fake NIR LIF node with tau and threshold."""

    def __init__(self, tau: float, v_threshold: float) -> None:
        """Store the fake node's parameters."""
        self.tau = tau
        self.v_threshold = v_threshold


class Conv2d:
    """Fake NIR Conv2d node (parameters irrelevant: it is refused)."""


def _graph(nodes: Dict[str, Any]) -> SimpleNamespace:
    """Return a fake graph chaining ``nodes`` in insertion order."""
    names = list(nodes)
    edges = list(zip(names, names[1:]))
    return SimpleNamespace(nodes=nodes, edges=edges)


def _affine_graph() -> SimpleNamespace:
    """Return Input -> Affine(bias) -> LIF -> Output."""
    return _graph({
        "input": Input(),
        "fc": Affine(
            np.array([[1.0, 0.0], [0.0, 2.0]], np.float32),
            np.array([3.0, -1.0], np.float32),
        ),
        "lif": LIF(10.0, 1.0),
        "output": Output(),
    })


def test_affine_bias_is_preserved_in_lowered_program() -> None:
    """The lowered dense layer carries the exact Affine bias values."""
    program = lowering.linear_program(_affine_graph())
    params = program["layers"][0]["params"]
    assert program["layers"][0]["kind"] == "Linear"
    assert params["bias"] is not None
    np.testing.assert_allclose(params["bias"], [3.0, -1.0])
    np.testing.assert_allclose(params["weight"], [[1.0, 0.0], [0.0, 2.0]])


def test_linear_without_bias_lowers_with_none_bias() -> None:
    """A bias-free Linear node lowers with an explicit ``None`` bias."""
    graph = _graph({
        "input": Input(),
        "fc": Linear(np.ones((3, 2), np.float32)),
        "output": Output(),
    })
    params = lowering.linear_program(graph)["layers"][0]["params"]
    assert params["bias"] is None


def test_malformed_bias_shape_is_rejected() -> None:
    """A bias that is not ``(out_features,)`` raises, never truncates."""
    graph = _graph({
        "input": Input(),
        "fc": Affine(
            np.ones((2, 2), np.float32), np.ones(5, np.float32)
        ),
        "output": Output(),
    })
    with pytest.raises(ValueError, match="bias"):
        lowering.linear_program(graph)


def test_weighted_consumer_applies_the_lowered_bias() -> None:
    """The vendor dense consumer adds the bias instead of dropping it."""
    pytest.importorskip("torch")
    import torch

    from spikeforge_targets.backends.api.vendors import _weighted

    value = torch.ones(2, 2)
    out = _weighted(np.eye(2, dtype=np.float32), value, np.array([3.0, -1.0]))
    np.testing.assert_allclose(out.numpy(), [[4.0, 0.0], [4.0, 0.0]])


def _conv_graph() -> SimpleNamespace:
    """Return Input -> Conv2d -> Output."""
    return _graph({
        "input": Input(),
        "conv": Conv2d(),
        "output": Output(),
    })


@pytest.mark.parametrize("target", ["speck", "xylo"])
def test_conv2d_is_refused_for_speck_and_xylo(target: str) -> None:
    """Conv2d lowering raises UnsupportedNodeError naming the target."""
    with pytest.raises(UnsupportedNodeError) as excinfo:
        lowering.linear_program(_conv_graph(), target=target)
    assert excinfo.value.node == "conv"
    assert excinfo.value.kind == "Conv2d"
    assert excinfo.value.target == target
    assert isinstance(excinfo.value, ValueError)


@pytest.mark.parametrize("target", ["speck", "xylo"])
def test_catalog_declares_no_conv2d_for_speck_or_xylo(
    target: str,
) -> None:
    """The matrix/catalog stance matches the lowering refusal."""
    spec = get_target(target)
    assert not spec.supports("Conv2d")
    assert "Conv2d" not in spec.supported


def test_speck_and_xylo_declare_affine() -> None:
    """Affine is declared now that its bias is preserved end to end."""
    assert get_target("speck").supports("Affine")
    assert get_target("xylo").supports("Affine")


def test_lava_and_spinnaker_catalog_entries_are_spec_only() -> None:
    """Catalog constraints say spec_only for lava_loihi2/spinnaker2 only."""
    by_name = {spec.name: spec for spec in builtin_targets()}
    for name in ("lava_loihi2", "spinnaker2"):
        assert by_name[name].constraints.get("execution") == "spec_only"
        assert "spec-only" in by_name[name].description
    for name in ("reference", "norse", "speck", "xylo"):
        assert "execution" not in by_name[name].constraints


def test_probes_never_report_spec_only_extras_available() -> None:
    """probe.extra_available is False for spec-only extras."""
    assert probe.is_spec_only("lava")
    assert probe.is_spec_only("spinnaker2")
    assert not probe.is_spec_only("speck")
    assert probe.extra_available("lava") is False
    assert probe.extra_available("spinnaker2") is False
    assert probe.report()["lava"] is False
    assert probe.report()["spinnaker2"] is False


def test_capability_matrix_marks_spec_only_targets_unavailable() -> None:
    """classify() reports unavailable for spec-only targets, always."""
    pytest.importorskip("nir")
    from spikeforge_targets.capability_matrix import classify

    graph = _affine_graph()
    for name in ("lava_loihi2", "spinnaker2"):
        matrix = classify(graph, get_target(name))
        assert matrix.available is False
        assert matrix.deployable() is False
        assert matrix.to_dict()["available"] is False


def test_vendor_compile_conv2d_raises_typed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VendorBackend.compile refuses Conv2d with UnsupportedNodeError."""
    pytest.importorskip("torch")
    from spikeforge_targets.backends.vendor_backend import (
        VendorBackend,
        vendor_backends,
    )

    # Force availability on so compile reaches the lowering.
    def _always_available(self: VendorBackend) -> bool:
        """Report available so compile reaches the lowering."""
        return True

    monkeypatch.setattr(VendorBackend, "available", _always_available)
    backends = vendor_backends()
    for name in ("speck", "xylo"):
        with pytest.raises(UnsupportedNodeError):
            backends[name].compile(_conv_graph(), None)
