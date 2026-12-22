# Visual Diphthongs: Pre-Downcast Fractionalized Color-Blending Manifolds, Layer-0 Art-Theory Opcodes, and the Pixel-Linguistic `PVF-T` Bridge

**Repository:** `Atlas3DSS/visual-diphthongs` (`PVFT-VISUAL-DIPHTHONGS-01`)  
**Companion Thesis Tracks:** [`Atlas3DSS/unlv-masters-thesis`](https://github.com/Atlas3DSS/unlv-masters-thesis) (`01_anthropology_linguistics`, `02_machine_learning`, `06_falsification_and_prior_updates`, `07_mathematics_quotient_manifold_bridges`)  
**Sister Primitives:** [`Atlas3DSS/dickes-switch`](https://github.com/Atlas3DSS/dickes-switch), [`Atlas3DSS/platos-kaleidoscope`](https://github.com/Atlas3DSS/platos-kaleidoscope), [`Atlas3DSS/monkey-fleas`](https://github.com/Atlas3DSS/monkey-fleas), [`Atlas3DSS/quotient-manifold-bridges`](https://github.com/Atlas3DSS/quotient-manifold-bridges)  
**Epistemic Boundary:** `certifies_zero_unknowns: false`.

---

## 1. Lead Result

Across five pre-registered verification and falsification tests (`VD-T1` through `VD-T5`) combining lossless `Kodak24` imagery, acoustic-phonetic vowel-glide trajectories, and live RTX 4090 silicon (`W10-21C v2`, `129.42 s`), four claims survived falsification and two honest failure boundaries surfaced:

1. **Pixel-Linguistic Diphthong Isomorphism — Generality Without Universality (`VD-T1`):** Collapsing local transitions to static averages (`ker(Pi)` projection) degrades dialect discrimination in both speech (`/aI/` across General American, Broad Australian, and Southern US: `98.33% -> 100.0%` with glide leaves; own-dialect NLL `20.44-20.80` vs foreign `35.26-148.60`) and lossless pixels (`Kodak24` Left-Half -> Right-Half: own-dialect leaf strictly beats every foreign leaf **`3/3`**, and beats the pooled global prior by **`3.6x`** on `kodim19` stone/fence [`0.01113` vs `0.04023` bits] and **`16.1x`** on `kodim23` iridescent parrots [`0.00600` vs `0.09638` bits]). **Honest `A1` intra-image seam:** on `kodim21` (smooth ocean/sky on left half, rocky lighthouse masonry on right half), own leaf still beats every foreign leaf (`0.03120` vs `0.05420`/`0.14266`), while the pooled global prior (`0.01466`) absorbs the missing masonry stratum.
2. **Pre-Downcast Continuous Color Blending vs Early 8-Bit Downcast (`VD-T2`):** Mixing Ultramarine Blue + Cadmium Yellow `50/50` via pre-downcast two-flux Kubelka-Munk (`OP_KUBELKA_MUNK_MIX`) yields **`3.01x` higher green chroma excess** (`+0.1127` vs `+0.0375` naive linear RGB mud; **`19.6 MacAdam JND`** separation). Across `12` thin glazing passes, downcasting early to 8-bit sRGB drives **`62.67%` of pixels past a `1.0 MacAdam JND` metamer break** (mean `1.498 JND`, max `4.186 JND`) and irreversibly destroys **`18.2%`** of distinct 12-bit chromatic blending states (`4,096 -> 3,351`).
3. **Framer's 4-Mat Tunable Dicke Switch Inside Exact $\ker(\text{LL})$ (`VD-T3`):** Holding the coarse viewing-distance anchor `LL(I)` strictly fixed on `kodim23` parrots (`128x128`), sweeping `K=4` sovereign mottled-mat/art-theory leaves (`Warm Ochre Scumble`, `Cool Cerulean Glaze`, `Pointillist Seurat Opponent Stipple`, `Woodblock Chiaroscuro`) across the `3`-simplex and opposite-polarity Dicke probes (`+1` vs `-1`) preserves **machine-epsilon zero coarse drift (`pre_downcast_ll_max_drift <= 2.22e-16`)** and exact **`Toggle-OFF = 0.0`**, while spanning **`0.426` to `2.218 MacAdam JND`** of physically valid optical blends ([`results/framers_4mat_dicke_switch_qa.png`](results/framers_4mat_dicke_switch_qa.png)).
4. **Layer-0 Art-Theory & Ophthalmologic Exclusion Opcodes (`VD-T4`):** Zero-weight deterministic primitives block **`10,000/10,000`** unphysical Stokes vectors ($I < 0$ or $\|(Q,U,V)\| > I$) with `0` clean false positives and exact Malus idempotence (`||M^2 - M||_inf < 1e-15`), clamp `14,966` gamut overflows (`0` residual), block `1,024/1,024` shadow chroma-bleed violations (`OP_CHIAROSCURO_LOCK`), and remove `5/5` isolated salt-and-pepper impulses (`OP_BRINE_NOGOOD_BLOCK`) with **`0.0` collateral drift** on coherent brushstrokes.
5. **Live RTX 4090 Neural + Sovereign `<50 KB` Artist Packs (`VD-T5`, `W10-21C v2`):** On unseen high-chroma `Kodak24` patches (`kodim19..24`), replacing 1-shot independent parallel HF prediction (`3.7934 bpd`, `JSD = 0.02013`) with a **4-Pass Checkerboard + Cross-Channel `(Y -> Co|Y -> Cg|Y,Co)` `0`-Pred-KV Diphthong Engine** cuts lossless bitrate to **`3.5544 bpd` (`-0.2390 bpd`)** and cuts visual diphthong divergence **`2.06x`** (`JSD = 0.00979`). Adding the zero-weight Layer-0 `2D VL` Diphthong N-Gram + EZW mask (convex mixture `w=0.15`) pushes further to **`3.5029 bpd` (`-0.2905 bpd` total, `JSD = 0.00912` = `2.21x` lower)**. Bolting sovereign **`32.8-46.6 KB`** artist packs (`1,248 B` `6-gon` `3.0 bpw` leaf + artist's own Left-Half `2D VL` table) onto unseen Right-Half canvases improves held-out `exact_hf_bpd` **`3/3`** (`-0.0712`, `-0.0166`, `-0.0346 bpd`), cuts JSD **`-40.4%`** on stone/fence and **`-61.0%`** on iridescent parrots, and unbolts with exact **`Toggle-OFF = 0.0`**. **Honest caveats:** `kodim21` JSD nudged `0.00342 -> 0.00563` across its left-ocean/right-cliff seam, and `kodim23` right-half covariance error spiked under tight left-half EZW envelopes (documented verbatim in [`results/w10_21c_v2_visual_diphthongs_4090.json`](results/w10_21c_v2_visual_diphthongs_4090.json)).

---

## 2. Mechanism: Why Visual Diphthongs and Phonetic Diphthongs Obey the Same Law

A phonetic diphthong (`/aI/`, `/aU/`, `/eI/`) is not a static midpoint vowel; it is a **local contextual transition trajectory** `(F1(t), F2(t)) -> (F1(t+1), F2(t+1))` whose glide carries regional dialect and individual voice. A **visual diphthong** is the exact 2D spatial-chromatic analogue: the local conditional transition $P(\text{HF}(y,x) \mid \text{LL}_{\text{local}}, \text{HF}_{\text{neighbors}}, (Y \to C_o \to C_g))$ across adjacent wavelet subbands and opponent color channels that carries wet-on-wet paint blending, brushstroke tooth, optical pointillism, and tetrachromat-discriminable chromatic contrast.

| Structural Axis | Linguistic Manifold (Speech / Dialects) | Visual Manifold (Pixels / Color Blending) |
|---|---|---|
| **Coarse Projection ($L_{\text{view}}$)** | Static midpoint vowel average / flat majority BPE | Lossy `8x/16x` VAE latent / `4:2:0` chroma subsampling |
| **Metamer Nullspace ($\ker(L_{\text{view}})$)** | Distinct regional glides collapsing to one midpoint | Distinct mottled-mat / glaze / brushstroke textures collapsing to one viewing-distance RGB |
| **Layer-0 Exact Geometry** | Formant trajectory & PanPhon articulatory invariants | Bijective `YCoCg-R` (Malvar 2003) + `CDF 5/3` (Sweldens 1996) + continuous pre-downcast float64 |
| **Layer-0 Exclusion Opcodes** | Articulatory / phonotactic physical impossibility rules | `OP_GAMUT_CLAMP`, `OP_EZW_ZEROTREE`, `OP_KUBELKA_MUNK_MIX`, `OP_CHIAROSCURO_LOCK`, `OP_MACADAM_JND`, `OP_MUELLER_POLARIZER`, `OP_BRINE_NOGOOD_BLOCK` |
| **Sovereign Local Leaf** | `<20 KB` dialect/speaker articulatory adapter (`Toggle-OFF = 0.0`) | `32.8-46.6 KB` (`1,248 B` `6-gon` leaf + `2D VL` adjacency table, `Toggle-OFF = 0.0`) |
| **Epistemic Scope** | **General** erasure law; **non-universal** dialect leaves | **General** erasure law; **non-universal** artist/material leaves |

### Linear-Algebra Nullspace Inversion & Framer's 4-Mat Dicke Switch

When a picture framer selects among four fixed mottled mat boards at viewing distance without editing the underlying painting, they solve an underdetermined inverse problem inside $\ker(L_{\text{view}})$:

$$I_{\text{plausible}}(\mathbf{w}, \sigma) = \mathcal{W}^{-1}\!\Big(\underbrace{\text{LL}(I_{\text{anchor}})}_{\text{fixed coarse anchor}}, \; \Pi_{\text{L0}}\!\Big(\text{HF}(I_{\text{anchor}}) + \sigma \sum_{k=1}^{4} w_k \, \Delta\text{HF}_k\Big)\Big), \qquad \sum_{k=1}^{4} w_k = 1, \; w_k \ge 0, \; \sigma \in [-1, +1]$$

Operating in continuous float64 **before** 8-bit sRGB downcast keeps $\|\text{LL}(I_{\text{plausible}}) - \text{LL}(I_{\text{anchor}})\|_{\infty} \le 2.22 \times 10^{-16}$ while letting opposite-polarity Dicke sweeps ($\sigma \in [-1, +1]$) explore the entire plausible fiber of physical blends along continuous `ROYGBIV` without violating gamut, polarization, or shadow-value constraints.

---

## 3. Visual Evidence

- **Framer's 4-Mat Tunable Dicke Switch (`VD-T3`, `kodim23` parrots):** [`results/framers_4mat_dicke_switch_qa.png`](results/framers_4mat_dicke_switch_qa.png)
- **Live RTX 4090 4-Pass Diphthongs & Sovereign Artist Packs (`VD-T5`, `kodim19`/`kodim21`/`kodim23`):** [`results/w10_21c_v2_visual_diphthongs_qa.png`](results/w10_21c_v2_visual_diphthongs_qa.png)

---

## 4. Reproduce & Verify Locally

Requirements: Python 3.10+, `numpy`, `Pillow`, and the public lossless `Kodak24` PNG set (`kodim19.png`, `kodim21.png`, `kodim23.png` in `/tmp/kodak24` or pass `--kodak-dir`).

```bash
python3 -B experiments/run_pvft_visual_diphthongs.py \
  --kodak-dir /tmp/kodak24 \
  --w10-21c-v2-json results/w10_21c_v2_visual_diphthongs_4090.json \
  --out-json results/pvft_visual_diphthongs_01.json \
  --out-png results/framers_4mat_dicke_switch_qa.png

python3 -B verify_visual_diphthongs.py --strict-sums
```

## 5. What This Does NOT Claim

- Every individual mathematical primitive is pre-2009 prior art credited in [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md); only the unified architectural coupling, pre-downcast $\ker(\text{LL})$ Dicke-switch formulation, and cross-domain `PVF-T` bridge are evaluated here.
- `VD-T5` trains on `32x32` patches of `Kodak24` (`18` train / `6` test images), not a full `1024x1024` text-to-image foundation model; production VAE grafting (`Flux2`, `Qwen-Image 2.1`, `SDXL`, `Ostris DI16`) is tracked separately.
- `certifies_zero_unknowns: false`.
