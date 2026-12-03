#!/usr/bin/env python3
"""Finite mapped simulation for the distinct N=2 binary-FSM mapping flow."""

from __future__ import annotations

import run_bgordeev_n2_mapped_sim_v2 as base


base.HARDWARE = base.BASE / "hardware-v2-nofsm/result.json"
base.OUT = base.BASE / "mapped-sim-v3-nofsm"
base.SCHEMA_VERSION = "monolith-bgordeev-n2-final-map-finite-sim-v3-nofsm"

if __name__ == "__main__":
    base.main()
