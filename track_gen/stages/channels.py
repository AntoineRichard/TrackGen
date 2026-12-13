"""The channel catalogue of the track and gate pipelines.

Canonical home is :mod:`track_gen.plugin.channels`; re-exported here to preserve
``track_gen.stages.channels`` compatibility.
"""
from __future__ import annotations

from ..plugin.channels import (
    BUILTIN_FAIL_BITS,
    CARRIED_CATALOGUE,
    CHANNELS,
    DOMAINS,
    ELEVATION_GATE_CHANNELS,
    FAIL,
    GATE_FAIL_BITS,
    INTERPS,
    PER_CLASS,
    PERS,
    PLUGIN_CHANNEL,
    PLUGIN_FAIL_BITS,
    REQUIRED_PORT,
    SEED,
    Channel,
    channel_domain,
    family_key,
    is_gate_channel,
    is_plugin_channel,
    required_port_domain,
)

__all__ = [
    "BUILTIN_FAIL_BITS",
    "CARRIED_CATALOGUE",
    "CHANNELS",
    "Channel",
    "DOMAINS",
    "ELEVATION_GATE_CHANNELS",
    "FAIL",
    "GATE_FAIL_BITS",
    "INTERPS",
    "PERS",
    "PLUGIN_CHANNEL",
    "SEED",
    "channel_domain",
    "family_key",
    "is_plugin_channel",
    "required_port_domain",
]
