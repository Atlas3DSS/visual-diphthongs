"""
Atlas Visual Diphthongs: Pre-Downcast Fractionalized Color-Blending Manifolds,
Layer-0 Art-Theory & Ophthalmologic Opcodes, and Framer's 4-Mat Dicke Switch.
"""

from .layer0_opcodes import (
    rgb_to_ycocg_r,
    ycocg_r_to_rgb,
    cdf53_2d_fwd_int,
    cdf53_2d_inv_int,
    cdf53_2d_fwd_float,
    cdf53_2d_inv_float,
    op_gamut_clamp,
    op_ezw_zerotree_clamp,
    op_kubelka_munk_mix,
    op_chiaroscuro_chevreul_lock,
    op_macadam_jnd_distance,
    op_mueller_polarizer_gate,
    op_brine_nogood_block,
    framers_4mat_dicke_ker_ll_blend,
)
from .residual_lattice_gate import (
    residual_lattice_gate_np,
    residual_lattice_loss_torch,
)

__all__ = [
    "rgb_to_ycocg_r",
    "ycocg_r_to_rgb",
    "cdf53_2d_fwd_int",
    "cdf53_2d_inv_int",
    "cdf53_2d_fwd_float",
    "cdf53_2d_inv_float",
    "op_gamut_clamp",
    "op_ezw_zerotree_clamp",
    "op_kubelka_munk_mix",
    "op_chiaroscuro_chevreul_lock",
    "op_macadam_jnd_distance",
    "op_mueller_polarizer_gate",
    "op_brine_nogood_block",
    "framers_4mat_dicke_ker_ll_blend",
    "residual_lattice_gate_np",
    "residual_lattice_loss_torch",
]
