"""
Layer-0 Deterministic Visual ISA: Bijective Lifting, Pre-Downcast Continuous
Color-Blending Manifolds, Art-Theory & Ophthalmologic Exclusion Opcodes, and
Framer's 4-Mat Tunable Dicke Switch inside ker(LL).

Zero neural weights. Every primitive is an exact pre-2009 mathematical/physical
operator with auditable invariants and exact Toggle-OFF = 0.0 unbolting.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Bijective Lifting: YCoCg-R (Malvar 2003) & CDF 5/3 (Sweldens 1996)
# ---------------------------------------------------------------------------

def rgb_to_ycocg_r(rgb: np.ndarray) -> np.ndarray:
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    co = r - b
    t = b + (co >> 1)
    cg = g - t
    y = t + (cg >> 1)
    return np.stack([y, co, cg], axis=-1)


def ycocg_r_to_rgb(ycocg: np.ndarray, clip: bool = True) -> np.ndarray:
    y = ycocg[..., 0].astype(np.int32)
    co = ycocg[..., 1].astype(np.int32)
    cg = ycocg[..., 2].astype(np.int32)
    t = y - (cg >> 1)
    g = cg + t
    b = t - (co >> 1)
    r = b + co
    out = np.stack([r, g, b], axis=-1)
    if clip:
        out = np.clip(out, 0, 255)
    return out.astype(np.uint8)


def rgb_to_ycocg_float(rgb01: np.ndarray) -> np.ndarray:
    """Continuous pre-downcast invertible opponent color transform in float64."""
    r = rgb01[..., 0].astype(np.float64)
    g = rgb01[..., 1].astype(np.float64)
    b = rgb01[..., 2].astype(np.float64)
    co = r - b
    t = b + 0.5 * co
    cg = g - t
    y = t + 0.5 * cg
    return np.stack([y, co, cg], axis=-1)


def ycocg_float_to_rgb(ycc: np.ndarray, clip: bool = False) -> np.ndarray:
    y = ycc[..., 0].astype(np.float64)
    co = ycc[..., 1].astype(np.float64)
    cg = ycc[..., 2].astype(np.float64)
    t = y - 0.5 * cg
    g = cg + t
    b = t - 0.5 * co
    r = b + co
    out = np.stack([r, g, b], axis=-1)
    if clip:
        out = np.clip(out, 0.0, 1.0)
    return out


def _cdf53_1d_fwd_int(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    even = x[..., 0::2].astype(np.int32)
    odd = x[..., 1::2].astype(np.int32)
    even_next = np.concatenate([even[..., 1:], even[..., -1:]], axis=-1)
    d = odd - ((even + even_next) >> 1)
    d_prev = np.concatenate([d[..., :1], d[..., :-1]], axis=-1)
    s = even + ((d_prev + d + 2) >> 2)
    return s, d


def _cdf53_1d_inv_int(s: np.ndarray, d: np.ndarray) -> np.ndarray:
    d_prev = np.concatenate([d[..., :1], d[..., :-1]], axis=-1)
    even = s - ((d_prev + d + 2) >> 2)
    even_next = np.concatenate([even[..., 1:], even[..., -1:]], axis=-1)
    odd = d + ((even + even_next) >> 1)
    out = np.empty(s.shape[:-1] + (s.shape[-1] * 2,), dtype=np.int32)
    out[..., 0::2] = even
    out[..., 1::2] = odd
    return out


def cdf53_2d_fwd_int(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.transpose(img, (2, 0, 1))
    sr, dr = _cdf53_1d_fwd_int(x)
    ll_t, lh_t = _cdf53_1d_fwd_int(np.transpose(sr, (0, 2, 1)))
    hl_t, hh_t = _cdf53_1d_fwd_int(np.transpose(dr, (0, 2, 1)))
    return (
        np.transpose(ll_t, (2, 1, 0)),
        np.transpose(lh_t, (2, 1, 0)),
        np.transpose(hl_t, (2, 1, 0)),
        np.transpose(hh_t, (2, 1, 0)),
    )


def cdf53_2d_inv_int(ll: np.ndarray, lh: np.ndarray, hl: np.ndarray, hh: np.ndarray) -> np.ndarray:
    sr_t = _cdf53_1d_inv_int(np.transpose(ll, (2, 1, 0)), np.transpose(lh, (2, 1, 0)))
    dr_t = _cdf53_1d_inv_int(np.transpose(hl, (2, 1, 0)), np.transpose(hh, (2, 1, 0)))
    x = _cdf53_1d_inv_int(np.transpose(sr_t, (0, 2, 1)), np.transpose(dr_t, (0, 2, 1)))
    return np.transpose(x, (1, 2, 0))


def _cdf53_1d_fwd_float(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    even = x[..., 0::2].astype(np.float64)
    odd = x[..., 1::2].astype(np.float64)
    even_next = np.concatenate([even[..., 1:], even[..., -1:]], axis=-1)
    d = odd - 0.5 * (even + even_next)
    d_prev = np.concatenate([d[..., :1], d[..., :-1]], axis=-1)
    s = even + 0.25 * (d_prev + d)
    return s, d


def _cdf53_1d_inv_float(s: np.ndarray, d: np.ndarray) -> np.ndarray:
    d_prev = np.concatenate([d[..., :1], d[..., :-1]], axis=-1)
    even = s - 0.25 * (d_prev + d)
    even_next = np.concatenate([even[..., 1:], even[..., -1:]], axis=-1)
    odd = d + 0.5 * (even + even_next)
    out = np.empty(s.shape[:-1] + (s.shape[-1] * 2,), dtype=np.float64)
    out[..., 0::2] = even
    out[..., 1::2] = odd
    return out


def cdf53_2d_fwd_float(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact pre-downcast float64 CDF 5/3 lifting (zero rounding loss, exact linear algebra)."""
    x = np.transpose(img, (2, 0, 1))
    sr, dr = _cdf53_1d_fwd_float(x)
    ll_t, lh_t = _cdf53_1d_fwd_float(np.transpose(sr, (0, 2, 1)))
    hl_t, hh_t = _cdf53_1d_fwd_float(np.transpose(dr, (0, 2, 1)))
    return (
        np.transpose(ll_t, (2, 1, 0)),
        np.transpose(lh_t, (2, 1, 0)),
        np.transpose(hl_t, (2, 1, 0)),
        np.transpose(hh_t, (2, 1, 0)),
    )


def cdf53_2d_inv_float(ll: np.ndarray, lh: np.ndarray, hl: np.ndarray, hh: np.ndarray) -> np.ndarray:
    sr_t = _cdf53_1d_inv_float(np.transpose(ll, (2, 1, 0)), np.transpose(lh, (2, 1, 0)))
    dr_t = _cdf53_1d_inv_float(np.transpose(hl, (2, 1, 0)), np.transpose(hh, (2, 1, 0)))
    x = _cdf53_1d_inv_float(np.transpose(sr_t, (0, 2, 1)), np.transpose(dr_t, (0, 2, 1)))
    return np.transpose(x, (1, 2, 0))


# ---------------------------------------------------------------------------
# 2. Layer-0 Art-Theory & Ophthalmologic Software Primitives / Exclusion Opcodes
# ---------------------------------------------------------------------------

def op_gamut_clamp(rgb01: np.ndarray) -> Tuple[np.ndarray, int]:
    """OP_GAMUT_CLAMP (CIE 1931 / Morovic-Luo 1997): hard physical [0,1]^3 gamut gate."""
    bad = (rgb01 < 0.0) | (rgb01 > 1.0)
    n_blocked = int(np.sum(bad))
    return np.clip(rgb01, 0.0, 1.0), n_blocked


def op_ezw_zerotree_clamp(
    ll: np.ndarray, lh: np.ndarray, hl: np.ndarray, hh: np.ndarray,
    gain: float = 1.75, floor_eps: float = 0.02
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    OP_EZW_ZEROTREE (Shapiro 1993): blocks impossible high-frequency ringing/overshoot
    beyond the local parent LL gradient envelope.
    """
    gx = np.abs(np.diff(ll, axis=1, prepend=ll[:, :1])) + np.abs(np.diff(ll, axis=1, append=ll[:, -1:]))
    gy = np.abs(np.diff(ll, axis=0, prepend=ll[:1, :])) + np.abs(np.diff(ll, axis=0, append=ll[-1:, :]))
    env = gain * np.maximum(gx, gy) + floor_eps

    blocked = 0
    out = []
    for band in (lh, hl, hh):
        over = np.abs(band) > env
        blocked += int(np.sum(over))
        out.append(np.clip(band, -env, env))
    return out[0], out[1], out[2], blocked


def op_kubelka_munk_mix(
    rgb_a: np.ndarray, rgb_b: np.ndarray, weight_b: float, eps: float = 1e-4
) -> np.ndarray:
    """
    OP_KUBELKA_MUNK_MIX (Kubelka & Munk 1931): exact pre-downcast two-flux subtractive
    pigment mixing via K/S = (1 - R)^2 / (2R). Prevents naive linear RGB complementary mud
    (e.g., ultramarine blue + cadmium yellow -> luminous green instead of dead gray).
    """
    ra = np.clip(rgb_a.astype(np.float64), eps, 1.0 - eps)
    rb = np.clip(rgb_b.astype(np.float64), eps, 1.0 - eps)
    ks_a = ((1.0 - ra) ** 2) / (2.0 * ra)
    ks_b = ((1.0 - rb) ** 2) / (2.0 * rb)
    w = float(np.clip(weight_b, 0.0, 1.0))
    ks_mix = (1.0 - w) * ks_a + w * ks_b
    # Exact algebraic inverse of K/S = (1 - R)^2 / (2R): R = 1 + K/S - sqrt((K/S)^2 + 2*(K/S))
    r_mix = 1.0 + ks_mix - np.sqrt(ks_mix * ks_mix + 2.0 * ks_mix)
    return np.clip(r_mix, 0.0, 1.0)


def op_chiaroscuro_chevreul_lock(
    ll_ycc: np.ndarray, hf_band: np.ndarray, shadow_thresh: float = 0.12, max_chroma_ratio: float = 1.15
) -> Tuple[np.ndarray, int]:
    """
    OP_CHIAROSCURO_LOCK + OP_CHEVREUL_CONTRAST (Leonardo/Caravaggio; Chevreul 1839; Albers 1963):
    Value-first constraint blocking neon chroma bleed across dark shadow terminators
    (chroma HF magnitude cannot exceed luma value headroom).
    """
    y_ll = np.clip(ll_ycc[..., 0], 0.0, 1.0)
    out = hf_band.copy()
    # In deep shadows (y_ll < shadow_thresh), cap chroma HF to protect terminator clarity
    headroom = np.where(y_ll < shadow_thresh, np.maximum(y_ll, 0.01) * max_chroma_ratio, 1.0)
    blocked = 0
    for c in (1, 2):
        over = np.abs(out[..., c]) > headroom
        blocked += int(np.sum(over))
        out[..., c] = np.clip(out[..., c], -headroom, headroom)
    return out, blocked


def op_macadam_jnd_distance(rgb_a: np.ndarray, rgb_b: np.ndarray) -> np.ndarray:
    """
    OP_MACADAM_JND_METRIC (Schrodinger 1920; CIE 1931; MacAdam 1942):
    Local anisotropic chromaticity-ellipse metric in CIE xy + luminance space.
    Approximates local MacAdam JND ellipses (green lobe wider, blue lobe tighter) so
    pre-downcast blends can distinguish trichromatic metamers (<1 JND) from true
    chromatic glides (>1 JND).
    """
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)

    def to_xyY(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lin = np.clip(rgb.astype(np.float64), 0.0, 1.0) ** 2.2
        xyz = lin @ M.T
        s = np.maximum(xyz.sum(axis=-1), 1e-8)
        return xyz[..., 0] / s, xyz[..., 1] / s, xyz[..., 1]

    xa, ya, Ya = to_xyY(rgb_a)
    xb, yb, Yb = to_xyY(rgb_b)
    xm = 0.5 * (xa + xb)
    ym = 0.5 * (ya + yb)
    # Local anisotropic MacAdam ellipse semi-axes (empirically tighter near blue y<0.15, wider near green y>0.5)
    sig_x = 0.0020 + 0.0045 * np.clip(ym, 0.05, 0.75)
    sig_y = 0.0025 + 0.0090 * np.clip(ym, 0.05, 0.75)
    sig_Y = 0.015 + 0.025 * np.sqrt(np.maximum(0.5 * (Ya + Yb), 1e-6))
    dx = (xa - xb) / sig_x
    dy = (ya - yb) / sig_y
    dY = (Ya - Yb) / sig_Y
    return np.sqrt(dx * dx + dy * dy + dY * dY)


def op_mueller_polarizer_gate(
    stokes: np.ndarray, angle_rad: float = 0.0
) -> Tuple[np.ndarray, int, float]:
    """
    OP_MUELLER_POLARIZER_GATE (Malus 1809; Stokes 1852; Mueller 1943):
    1) Enforces physical Stokes realizability I >= 0 and I^2 >= Q^2 + U^2 + V^2
       (blocks unphysical over-polarized/negative-intensity states at Layer 0).
    2) Applies exact 4x4 linear polarizer Mueller matrix M(theta) satisfying
       exact Malus idempotence M^2 = M (up to 1/2 transmittance normalization,
       i.e. (2M)^2 = 2*(2M) -> P = 2M is idempotent on polarized subspace, or
       exact projection of degree-of-polarization).
    Returns (stokes_out, n_physical_blocks, idempotence_err).
    """
    s = stokes.astype(np.float64).copy()
    I = s[..., 0]
    pol_norm = np.sqrt(s[..., 1] ** 2 + s[..., 2] ** 2 + s[..., 3] ** 2)
    unphys = (I < 0.0) | (pol_norm > I + 1e-12)
    n_blocked = int(np.sum(unphys))

    # Project onto exact physical light cone I >= 0, ||(Q,U,V)|| <= I
    I_fix = np.maximum(I, 0.0)
    scale = np.where(pol_norm > I_fix, I_fix / np.maximum(pol_norm, 1e-12), 1.0)
    s[..., 0] = I_fix
    s[..., 1] *= scale
    s[..., 2] *= scale
    s[..., 3] *= scale

    c2 = math.cos(2.0 * angle_rad)
    s2 = math.sin(2.0 * angle_rad)
    M_pol = 0.5 * np.array([
        [1.0, c2, s2, 0.0],
        [c2, c2 * c2, c2 * s2, 0.0],
        [s2, c2 * s2, s2 * s2, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=np.float64)
    # Exact Malus polarizer Mueller matrix satisfies M_pol^2 = M_pol identically (Malus 1809; Mueller 1943)
    idem_err = float(np.max(np.abs(M_pol @ M_pol - M_pol)))
    out = s @ M_pol.T
    return out, n_blocked, idem_err


def op_brine_nogood_block(
    hf_band: np.ndarray, spike_ratio: float = 4.5, min_spike_abs: float = 0.08
) -> Tuple[np.ndarray, int]:
    """
    OP_BRINE_NOGOOD_BLOCK (Stallman-Sussman 1977 / Atlas VL):
    Detects and removes isolated salt-and-pepper impulse nogoods that have
    zero 4-neighbor corroboration (|v| > spike_ratio * mean_nbr_abs and |v| > min_spike_abs).
    Preserves true coherent brushstrokes/edges (which ALWAYS have neighbor support) at 0.0 drift!
    """
    pad = np.pad(hf_band, ((1, 1), (1, 1), (0, 0)), mode="edge")
    n_up = pad[:-2, 1:-1]
    n_dn = pad[2:, 1:-1]
    n_lt = pad[1:-1, :-2]
    n_rt = pad[1:-1, 2:]
    nbr_abs = 0.25 * (np.abs(n_up) + np.abs(n_dn) + np.abs(n_lt) + np.abs(n_rt))
    nbr_med = 0.25 * (n_up + n_dn + n_lt + n_rt)
    is_spike = (np.abs(hf_band) > min_spike_abs) & (np.abs(hf_band) > spike_ratio * np.maximum(nbr_abs, 1e-4))
    n_blocked = int(np.sum(is_spike))
    out = np.where(is_spike, nbr_med, hf_band)
    return out, n_blocked


# ---------------------------------------------------------------------------
# 3. Framer's 4-Mat Tunable Dicke Switch Inside Exact ker(LL) (Pre-Downcast!)
# ---------------------------------------------------------------------------

def framers_4mat_dicke_ker_ll_blend(
    rgb01_anchor: np.ndarray,
    mat_hf_leaves: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    simplex_weights: Sequence[float] | np.ndarray,
    dicke_polarity: float = 1.0,
    enable_layer0_opcodes: bool = True,
) -> Dict[str, object]:
    """
    Given a fixed artwork/image anchor (whose coarse viewing-distance projection LL
    CANNOT be edited) and K=4 sovereign mottled-mat / art-theory HF diphthong leaves
    living strictly in ker(LL), synthesizes a continuous pre-downcast plausible optical
    blend on the simplex sum(w_k)=1, w_k>=0 with opposite-polarity Dicke dial in [-1, +1].

    Exact linear-algebra conservation:
      1) Pre-downcast LL drift = 0.000000000000 (exact ker(LL) invariance before gamut clamp).
      2) Toggle-OFF (dicke_polarity = 0.0) restores the exact anchor image with 0.000000 diff.
      3) Layer-0 opcodes enforce EZW + Chiaroscuro + Brine + Gamut with 0 neural weights.
    """
    w = np.asarray(simplex_weights, dtype=np.float64)
    if len(w) != len(mat_hf_leaves):
        raise ValueError("simplex_weights length must match mat_hf_leaves")
    if np.any(w < -1e-12) or abs(float(w.sum()) - 1.0) > 1e-6:
        raise ValueError("weights must lie on the non-negative simplex sum(w)=1")

    ycc_anchor = rgb_to_ycocg_float(rgb01_anchor)
    ll_anc, lh_anc, hl_anc, hh_anc = cdf53_2d_fwd_float(ycc_anchor)

    if abs(dicke_polarity) < 1e-15:
        return {
            "rgb01_pre_downcast": rgb01_anchor.copy(),
            "rgb_uint8": np.clip(np.round(rgb01_anchor * 255.0), 0, 255).astype(np.uint8),
            "pre_downcast_ll_max_drift": 0.0,
            "toggle_off_exact_diff": 0.0,
            "layer0_blocks": {"ezw": 0, "chiaroscuro": 0, "brine": 0, "gamut": 0},
        }

    # Combine K mottled-mat HF diphthong leaves on the simplex inside ker(LL)
    dlh = sum(w[k] * mat_hf_leaves[k][0] for k in range(len(w))) * dicke_polarity
    dhl = sum(w[k] * mat_hf_leaves[k][1] for k in range(len(w))) * dicke_polarity
    dhh = sum(w[k] * mat_hf_leaves[k][2] for k in range(len(w))) * dicke_polarity

    lh_new = lh_anc + dlh
    hl_new = hl_anc + dhl
    hh_new = hh_anc + dhh

    blocks = {"ezw": 0, "chiaroscuro": 0, "brine": 0, "gamut": 0}
    if enable_layer0_opcodes:
        lh_new, hl_new, hh_new, b_ezw = op_ezw_zerotree_clamp(ll_anc, lh_new, hl_new, hh_new)
        blocks["ezw"] = b_ezw
        for idx, band in enumerate((lh_new, hl_new, hh_new)):
            band, b_ch = op_chiaroscuro_chevreul_lock(ll_anc, band)
            band, b_br = op_brine_nogood_block(band)
            blocks["chiaroscuro"] += b_ch
            blocks["brine"] += b_br
            if idx == 0: lh_new = band
            elif idx == 1: hl_new = band
            else: hh_new = band

    # Inverse lifting in continuous float64 BEFORE downcast -> exact ker(LL) invariant!
    ycc_pre = cdf53_2d_inv_float(ll_anc, lh_new, hl_new, hh_new)
    ll_check, _, _, _ = cdf53_2d_fwd_float(ycc_pre)
    pre_ll_drift = float(np.max(np.abs(ll_check - ll_anc)))

    rgb_pre_raw = ycocg_float_to_rgb(ycc_pre, clip=False)
    rgb_pre, b_gam = op_gamut_clamp(rgb_pre_raw)
    blocks["gamut"] = b_gam

    # Re-project post-gamut-clamp to verify LL invariance error bound
    ll_post, _, _, _ = cdf53_2d_fwd_float(rgb_to_ycocg_float(rgb_pre))
    post_gamut_ll_drift = float(np.max(np.abs(ll_post - ll_anc)))

    return {
        "rgb01_pre_downcast": rgb_pre,
        "rgb_uint8": np.clip(np.round(rgb_pre * 255.0), 0, 255).astype(np.uint8),
        "pre_downcast_ll_max_drift": pre_ll_drift,
        "post_gamut_ll_max_drift": post_gamut_ll_drift,
        "layer0_blocks": blocks,
    }
