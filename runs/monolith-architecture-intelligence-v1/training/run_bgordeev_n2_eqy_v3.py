#!/usr/bin/env python3
"""Extend the N=2 selected-cut sequential mapping proof beyond full latency."""

from __future__ import annotations

from run_bgordeev_n2_source_campaign_v1 import TRACK
import run_bgordeev_n2_eqy_v2 as base


base.OUT = TRACK / "source-expansion/bgordeev-int8-matmul-n2-source-pair-v1/source-map-eqy-v3/sequential"
base.TIMEOUT = 300
base.DEPTH = 20
base.SCHEMA_VERSION = "monolith-bgordeev-n2-source-map-eqy-v3"

if __name__ == "__main__":
    base.main()
