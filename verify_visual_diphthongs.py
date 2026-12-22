#!/usr/bin/env python3
"""
Standalone strict verifier for Atlas3DSS/visual-diphthongs (PVFT-VISUAL-DIPHTHONGS-01).
Checks SHA256SUMS.txt, all VD-T1..VD-T5 JSON invariants, live Layer-0 opcode math,
exact Toggle-OFF = 0.0, and public-copy hygiene.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import typing
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from visual_diphthongs.layer0_opcodes import (
    cdf53_2d_fwd_int,
    cdf53_2d_inv_int,
    framers_4mat_dicke_ker_ll_blend,
    op_mueller_polarizer_gate,
    rgb_to_ycocg_r,
    ycocg_r_to_rgb,
)


def check_sha256_sums() -> None:
    sums = REPO / "SHA256SUMS.txt"
    if not sums.exists():
        raise AssertionError("SHA256SUMS.txt missing")
    lines = [ln.strip() for ln in sums.read_text().splitlines() if ln.strip()]
    for ln in lines:
        digest, rel = ln.split(None, 1)
        rel = rel.lstrip("*")
        p = REPO / rel
        if not p.exists():
            raise AssertionError(f"Missing sealed file: {rel}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != digest:
            raise AssertionError(f"SHA256 mismatch for {rel}: got {got}, expected {digest}")
    print(f"  [SHA256] {len(lines)}/{len(lines)} --strict OK")


def check_public_hygiene() -> None:
    banned = [re.compile(r"\bwalk\s+the\s+dogs?\b", re.I), re.compile(r"\b4\s+dogs?\b", re.I), re.compile(r"\bdog-[0-9]\b", re.I)]
    for fn in ("README.md", "ACKNOWLEDGEMENTS.md", "verify_visual_diphthongs.py"):
        txt = (REPO / fn).read_text()
        for pat in banned:
            if pat.search(txt):
                raise AssertionError(f"Public-copy hygiene violation in {fn}: {pat.pattern}")
    print("  [HYGIENE] Public-copy Rule-7b clean (0 violations)")


def check_live_layer0_math() -> None:
    hints = typing.get_type_hints(framers_4mat_dicke_ker_ll_blend)
    assert "simplex_weights" in hints, "typing.get_type_hints failed on framers_4mat_dicke_ker_ll_blend"

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    ll, lh, hl, hh = cdf53_2d_fwd_int(rgb_to_ycocg_r(img))
    rec = ycocg_r_to_rgb(cdf53_2d_inv_int(ll, lh, hl, hh), clip=False)
    assert np.array_equal(img, rec), "Integer YCoCg-R + CDF 5/3 bijection failed"

    stokes = np.array([[-0.5, 0.2, 0.1, 0.0], [1.0, 1.5, 0.0, 0.0]], dtype=np.float64)
    out, n_blk, idem = op_mueller_polarizer_gate(stokes, angle_rad=math.pi / 5.0)
    assert n_blk == 2, f"Expected 2 Stokes blocks, got {n_blk}"
    assert idem < 1e-15, f"Malus idempotence failed: {idem}"
    print(f"  [LAYER0] Exact bijection 0 err | get_type_hints OK | Mueller 2/2 blocked | Malus ||M^2-M||={idem:.2e}")


def check_results_json() -> None:
    p = REPO / "results" / "pvft_visual_diphthongs_01.json"
    data = json.loads(p.read_text())
    assert data["certifies_zero_unknowns"] is False
    assert data["integer_bijection_sha256_proof"] == "3/3"
    assert data["all_local_tests_pass"] is True
    assert data["tests"]["VD_T3"]["toggle_off_exact_max_abs_diff"] == 0.0
    assert data["tests"]["VD_T3"]["max_pre_downcast_ll_drift_across_all_probes"] < 1e-12
    assert data["tests"]["VD_T4"]["mueller_residual_violations"] == 0
    assert data["tests"]["VD_T4"]["brine_coherent_brushstroke_drift"] == 0.0
    t5 = data["tests"]["VD_T5_live_rtx4090"]
    assert t5 is not None
    assert t5["global_unseen_test"]["arm2b_4pass_vl_ezw_exact_hf_bpd"] < t5["global_unseen_test"]["arm1_oneshot_exact_hf_bpd"]
    for dk, dv in t5["sovereign_local_artist_packs"].items():
        assert dv["toggle_off_diff"] == 0.0, f"Toggle-OFF failed for {dk}"
        assert dv["delta_bpd"] < 0.0, f"Expected lossless bpd gain for {dk}"

    # Verify companion W10-21A/B/C(V100)/D sealed evidence JSONs
    for rel in (
        "results/w10_21a_atlas_eyes_reverse_lossless_pixel_ar_4090.json",
        "results/w10_21b_prod_vae_killer_plato_leaf_showdown_bw.json",
        "results/w10_21c_v2_visual_diphthongs_v100.json",
        "results/w10_21d_curve_diphthongs_percussion_4090.json",
    ):
        obj = json.loads((REPO / rel).read_text())
        assert obj["certifies_zero_unknowns"] is False, f"{rel} missing certifies_zero_unknowns=false"
    w21b = json.loads((REPO / "results/w10_21b_prod_vae_killer_plato_leaf_showdown_bw.json").read_text())
    assert w21b["results"]["path_b1_flux2_plus_atlas_6gon_leaf"]["toggle_off_max_abs_diff"] == 0.0
    assert w21b["results"]["path_b1_ostris_di16_plus_atlas_6gon_leaf"]["toggle_off_max_abs_diff"] == 0.0
    print("  [JSON] Verified VD-T1..VD-T5 + W10-21A/B/C(V100)/D (all certifies_zero_unknowns=false)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict-sums", action="store_true")
    args = ap.parse_args()
    check_live_layer0_math()
    check_results_json()
    check_public_hygiene()
    if args.strict_sums:
        check_sha256_sums()
    print("VERIFY_VISUAL_DIPHTHONGS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
