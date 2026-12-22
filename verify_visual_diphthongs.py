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
from visual_diphthongs.residual_lattice_gate import (
    residual_lattice_gate_np,
    residual_lattice_loss_torch,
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
    for fn in ("README.md", "ACKNOWLEDGEMENTS.md", "verify_visual_diphthongs.py", "visual_diphthongs/residual_lattice_gate.py"):
        txt = (REPO / fn).read_text()
        for pat in banned:
            if pat.search(txt):
                raise AssertionError(f"Public-copy hygiene violation in {fn}: {pat.pattern}")
    for p in REPO.rglob("*.json"):
        if ".git" not in p.parts:
            assert "/home/" not in p.read_text(encoding="utf-8", errors="ignore"), f"Home path leak in {p}"
    print("  [HYGIENE] Public-copy Rule-7b + zero home-path JSON check clean (0 violations)")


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

    # Verify hardened native-1x full-Nyquist residual lattice gate + Toggle-OFF = 0.0
    yy, xx = np.mgrid[0:64, 0:64]
    base_f = 0.5 + 0.2 * np.sin(2.0 * math.pi * xx / 17.0) * np.cos(2.0 * math.pi * yy / 23.0)
    off_g = residual_lattice_gate_np(base_f + 0.1, base_f, enabled=False)
    assert off_g["z_4fold"] == 0.0 and off_g["z_axial"] == 0.0 and off_g["pass_gate"] is True
    clean_g = residual_lattice_gate_np(base_f + 0.01 * rng.normal(size=(64, 64)), base_f)
    assert clean_g["pass_gate"] is True, f"Clean noise failed lattice gate: {clean_g}"
    bad_s2 = residual_lattice_gate_np(base_f + 0.03 * ((-1.0) ** (xx + yy)), base_f)
    assert bad_s2["pass_gate"] is False and bad_s2["nyquist_corner_z"] > 100.0, f"Missed stride-2 checkerboard: {bad_s2}"
    bad_1d = residual_lattice_gate_np(base_f + 0.04 * np.cos(2.0 * math.pi * yy / 4.0), base_f)
    assert bad_1d["z_axial"] > clean_g["z_axial"] * 10.0, f"Missed 1D banding: {bad_1d}"
    # Hardening tests (v2.1): odd-H=63 exact reflection + Nyquist guard, joint HDR scaling (1.6 vs 1.0), NaN & <16 fail-closed
    yy63, xx63 = np.mgrid[0:63, 0:63]
    b63 = 0.5 + 0.2 * np.sin(2.0 * math.pi * xx63 / 17.0)
    g63_chk = residual_lattice_gate_np(b63 + 0.04 * np.cos(2.0 * math.pi * xx63 / 4.0) * np.cos(2.0 * math.pi * yy63 / 4.0), b63)
    assert g63_chk["nyquist_corner_z"] == 0.0 and g63_chk["pass_gate"] is False, f"Odd-H=63 stride-4 failed: {g63_chk}"
    # Joint HDR overshoot: base in [0,1], out adds smooth Gaussian bump peaking at 1.6 -> must NOT divide out by 255
    hdr_bump = 0.9 * np.exp(-(((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (2.0 * 10.0 ** 2)))
    hdr_out = base_f + hdr_bump + 0.01 * rng.normal(size=(64, 64))
    assert float(hdr_out.max()) > 1.5 and float(base_f.max()) <= 1.0
    g_hdr = residual_lattice_gate_np(hdr_out, base_f)
    assert g_hdr["pass_gate"] is True, f"Joint HDR overshoot failed: {g_hdr}"
    for bad_in in (np.full((64, 64), np.nan), np.zeros((12, 12))):
        try:
            residual_lattice_gate_np(bad_in, np.zeros_like(bad_in))
            raise AssertionError("Expected fail-closed ValueError")
        except ValueError:
            pass
    torch_note = "torch=skip"
    try:
        import torch

        tb = torch.tensor(base_f, dtype=torch.float32)[None, None, :, :]
        to = (tb + 0.03 * torch.tensor((-1.0) ** (xx + yy), dtype=torch.float32)[None, None, :, :]).detach().requires_grad_(True)
        assert float(residual_lattice_loss_torch(to, tb, enabled=False).item()) == 0.0
        loss = residual_lattice_loss_torch(to, tb, enabled=True)
        loss.backward()
        assert float(loss.item()) > 1.0 and torch.isfinite(to.grad).all() and float(to.grad.abs().max().item()) > 0.0
        torch_note = f"torch_loss={loss.item():.2f} grad=OK"
    except ImportError:
        pass
    print(
        f"  [LAYER0] Exact bijection 0 err | get_type_hints OK | Mueller 2/2 blocked | Malus ||M^2-M||={idem:.2e} | "
        f"LatticeGate clean={clean_g['z_4fold']:.1f} vs s2={bad_s2['nyquist_corner_z']:.1f} ({torch_note})"
    )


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
        "results/w10_22e_v2_native_nyquist_lattice_gate.json",
    ):
        obj = json.loads((REPO / rel).read_text())
        assert obj["certifies_zero_unknowns"] is False, f"{rel} missing certifies_zero_unknowns=false"
    w22e = json.loads((REPO / "results/w10_22e_v2_native_nyquist_lattice_gate.json").read_text())
    assert w22e["toggle_off_err"] == 0.0
    assert w22e["kodak24_native_1x"]["pooled_96_checker_auroc"] >= 0.98
    assert w22e["real_7_vaes_native_1x"]["v2_all_below_20_clean_floor"] == "7/7"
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
