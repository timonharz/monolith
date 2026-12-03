#!/usr/bin/env python3
"""Default EQY attempt on fresh N=2 maps with binary FSM encoding retained."""

from __future__ import annotations

from run_bgordeev_n2_source_campaign_v1 import TRACK
import run_bgordeev_n2_eqy_v1 as base


base.HARDWARE_FOLDER = "hardware-v2-nofsm"
base.HARDWARE = base.BASE / "hardware-v2-nofsm/result.json"
base.OUT = base.BASE / "source-map-eqy-v4-nofsm"
base.SCHEMA_VERSION = "monolith-bgordeev-n2-source-map-eqy-v4-nofsm"

if __name__ == "__main__":
    base.main()
