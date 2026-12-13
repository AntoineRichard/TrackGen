"""The 0.4 plugin boundary accepts Stage subclasses only."""
from __future__ import annotations

import importlib
import types

import pytest

from track_gen import plugin
from track_gen.pipeline import PipelineSpec


def test_generator_spec_is_removed():
    assert not hasattr(plugin, "GeneratorSpec")
    assert "GeneratorSpec" not in plugin.__all__


@pytest.mark.parametrize("kind", ["generator", "gate_generator"])
def test_generator_registries_require_a_stage(plugin_registry, kind):
    old_spec = types.SimpleNamespace(name="test.old", generate=lambda *a: None,
                                     alloc_scratch=lambda config: None)
    with pytest.raises(TypeError, match=f"{kind}.*Stage subclass"):
        plugin_registry.add(old_spec, kind=kind)


@pytest.mark.parametrize("module", ["generator_registry", "gate_generator_registry"])
def test_legacy_registry_module_is_removed(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"track_gen._kernels.{module}")


def test_pipeline_v1_spec_is_rejected():
    with pytest.raises(ValueError, match="format"):
        PipelineSpec.from_dict({"format": "track_gen.pipeline/1", "batch": {},
                                "stages": []})


def test_runner_rejects_context_free_stream_adapter():
    from track_gen.exec import GraphRunner

    with pytest.raises(TypeError, match="legacy_stream"):
        GraphRunner("cpu", capturable=True, legacy_stream=True)
