# Visual Diphthongs: Pre-Downcast Fractionalized Color-Blending Manifolds, Layer-0 Art-Theory Opcodes, Production VAE Lossless-Closure Audits, and the Pixel-Linguistic `PVF-T` Bridge

**Repository:** `Atlas3DSS/visual-diphthongs` (`PVFT-VISUAL-DIPHTHONGS-01` + `W10-21A/B/C/D`)  
**License:** Apache-2.0 (see [`LICENSE`](LICENSE))  
**Hugging Face Mirror:** [datasets/Atlas3D/visual-diphthongs](https://huggingface.co/datasets/Atlas3D/visual-diphthongs)  
**Companion Thesis Tracks:** [`Atlas3DSS/unlv-masters-thesis`](https://github.com/Atlas3DSS/unlv-masters-thesis) (`01_anthropology_linguistics`, `02_machine_learning`, `06_falsification_and_prior_updates`, `07_mathematics_quotient_manifold_bridges`)  
**Sister Primitives:** [`Atlas3DSS/dickes-switch`](https://github.com/Atlas3DSS/dickes-switch), [`Atlas3DSS/platos-kaleidoscope`](https://github.com/Atlas3DSS/platos-kaleidoscope), [`Atlas3DSS/monkey-fleas`](https://github.com/Atlas3DSS/monkey-fleas), [`Atlas3DSS/quotient-manifold-bridges`](https://github.com/Atlas3DSS/quotient-manifold-bridges)  
**Epistemic Boundary:** `certifies_zero_unknowns: false`.

---

## 1. Lead Results

Across pre-registered CPU/optical verification (`VD-T1`..`VD-T4`), live RTX 4090 & Tesla V100 `sm_70` cross-hardware silicon (`W10-21A`, `W10-21C v2`, `W10-21D`), and real production VAEs on Blackwell PRO 6000 (`W10-21B`: `Flux2`, `Qwen-Image 2.1`, `MiniMax H3`, `SDXL`, `Ostris DI16 v1`), six empirical findings landed alongside explicit honest limits:

1. **Production VAE Lossless-Closure Kill Shot (`W10-21B`, Blackwell PRO 6000, `512x512` unseen `Kodak24`):** Even **after** running a **`336 MB–1.17 GB`** production VAE (`Flux2`, `Qwen-Image 2.1`, `MiniMax H3`, `Ostris DI16`), closing their reconstruction error back to bit-exact pixels still costs **`3.812–4.698 bpd`** — **more bits than encoding the raw image from scratch with 1996 `LOCO-I` (`3.726 bpd`) or our `15M` bijective wavelet engine (`3.164–3.170 bpd`)**. Every tested production VAE discards more pixel-space diphthong entropy than a 1996 lossless codec needs for the entire image.
2. **Pixel-Linguistic Diphthong Isomorphism — Generality Without Universality (`VD-T1`):** Collapsing local transitions to static averages (`ker(Pi)`) degrades dialect discrimination in both speech (`/aI/` across General American, Broad Australian, Southern US: `98.33% -> 100.0%`; own-dialect NLL `20.44–20.80` vs foreign `35.26–148.60`) and lossless pixels (`Kodak24` Left->Right: own leaf strictly beats every foreign leaf **`3/3`**, and beats the pooled global prior **`3.6x`** on `kodim19` [`0.01113` vs `0.04023` b] and **`16.1x`** on `kodim23` parrots [`0.00600` vs `0.09638` b]). **Honest `A1` intra-image seam:** on `kodim21` (smooth ocean left half vs rocky lighthouse masonry right half), own leaf beats both foreign leaves (`0.03120` vs `0.05420`/`0.14266`), while the pooled prior (`0.01466`) absorbs the missing masonry stratum.
3. **Pre-Downcast Continuous Blending vs Early 8-Bit Downcast (`VD-T2`):** Mixing Ultramarine Blue + Cadmium Yellow `50/50` via pre-downcast two-flux Kubelka-Munk (`OP_KUBELKA_MUNK_MIX`) retains **`3.01x` higher green chroma excess** (`+0.1127` vs `+0.0375` naive linear RGB mud; **`19.6 MacAdam JND`**). Across `12` thin glazing passes, early 8-bit downcast pushes **`62.67%` of pixels past `1.0 MacAdam JND`** (mean `1.498`, max `4.186 JND`) and destroys **`18.2%`** of 12-bit chromatic states (`4,096 -> 3,351`).
4. **Framer's 4-Mat Tunable Dicke Switch Inside Exact $\ker(\text{LL})$ (`VD-T3`):** Holding coarse `LL(I)` fixed on `kodim23` parrots (`128x128`), sweeping four sovereign mottled-mat leaves (`Warm Ochre`, `Cool Cerulean`, `Seurat Opponent Stipple`, `Woodblock Chiaroscuro`) across the `3`-simplex and opposite-polarity Dicke probes (`+1`/`-1`) holds **`pre_downcast_ll_max_drift <= 2.22e-16`** and **`Toggle-OFF = 0.0`**, spanning **`0.426–2.218 MacAdam JND`** of physically valid blends.
5. **Layer-0 Art-Theory & Ophthalmologic Exclusion Opcodes (`VD-T4`):** Zero-weight deterministic primitives block **`10,000/10,000`** unphysical Stokes vectors (`0` residual, `0` clean FP, Malus `||M^2 - M|| = 0.00e+00`), clamp `14,966` gamut overflows (`0` residual), block `1,024/1,024` shadow chroma-bleeds (`OP_CHIAROSCURO_LOCK`), and remove `5/5` isolated salt-and-pepper spikes (`OP_BRINE_NOGOOD_BLOCK`) with **`0.0` collateral drift** on coherent brushstrokes.
6. **Cross-Hardware 4-Pass Diphthongs (`W10-21C v2`, RTX 4090 + Tesla V100 `sm_70`) & Curve-Manifold Style Hinges (`W10-21D`, RTX 4090):** Replacing 1-shot parallel HF (`3.7934` 4090 / `3.7527` V100 bpd) with 4-Pass Checkerboard `(Y->Co->Cg)` + Layer-0 `2D VL`/EZW hits **`3.5029 bpd` (4090) / `3.5038 bpd` (V100)** (`2.21x–2.23x` lower visual diphthong JSD), and sovereign **`32.8–46.6 KB`** artist packs win **`3/3`** unseen Right-Half `bpd` on both GPUs (`-40.4%` to `-68.6%` JSD on stone/parrots, `Toggle-OFF = 0.0`). Adding causal `8`-channel Curve-Manifold inputs (`Structure Tensor` + `2.5D` impasto normals + edge-hinge mask, `W10-21D`) wins **`5/5`** geometric metrics (`+0.118 dB`, `-4.5%` brushstroke angle error, `-6.2%` coherence error, `7.31x` less cross-fade mud under a palette-knife hinge).

---

## 2. Production VAE & Ostris DI16 Showdown (`W10-21B`, Blackwell PRO 6000)

![Production VAE, Ostris DI16, and 20.4 KB 6-gon Graft Showdown on Unseen Kodak24 512x512](results/w10_21b_prod_vae_ostris_showdown_qa.png)

Source: [`results/w10_21b_prod_vae_killer_plato_leaf_showdown_bw.json`](results/w10_21b_prod_vae_killer_plato_leaf_showdown_bw.json) (`38.24 s`, unseen `kodim19..24` at `512x512`) vs lossless from-scratch baselines in [`results/w10_21a_atlas_eyes_reverse_lossless_pixel_ar_4090.json`](results/w10_21a_atlas_eyes_reverse_lossless_pixel_ar_4090.json):

| Model | Weights | `ms/512` | PSNR (`dB`) | `HF Lap PSNR` | `HF Energy` | `Sobel Str` | **Lossless Residual / Total (`bpd`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Reference: Classical `LOCO-I` (1996, 0 weights, raw lossless)* | `0 MB` | unmeasured (CPU) | lossless | lossless | `1.000` | `1.000` | **`3.726` total** |
| *Reference: Atlas Reverse `15M` (`0`-Pred-KV + Layer-0 VL/EZW, raw lossless)* | `~60 MB` | unmeasured at `512x512` (`0.66 ms`/`32x32` patch, RTX 4090) | lossless | lossless | `1.000` | `1.000` | **`3.170` total** |
| **`Flux2_VAE`** (`84.1M`, Black Forest Labs) | `336.2 MB` | `56.0` | **`33.80`** | `21.75` | `0.993` | `0.990` | **`3.812` residual** |
| **`QwenImage_2p1_VAE`** (`337.7M`, Alibaba Qwen) | `675.5 MB` | `213.6` | `32.13` | `20.39` | `0.763` | `0.930` | **`3.894` residual** |
| **`Ostris_DI16_v1`** (`129.1M`, `0.166 bpd` FSQ) | `~516 MB` | **`26.9`** | `26.50` | `17.13` | `0.711` | `0.885` | **`4.695` residual** |
| **`MiniMax_H3_Image_VAE`** (`584.2M`) | `1,168.5 MB` | `577.6` | `25.85` | `16.37` | `1.027` | `1.005` | **`4.698` residual** |
| **`Flux2 + 20.43 KB` `6-gon` Leaf (`1.43 ms`)** | `+20.4 KB` | `+1.43` | **`33.95 (+0.16)`** | **`22.26 (+0.51)`** | `0.739` | `32.04 dB` | `3.832` (`Toggle-OFF=0.0`) |
| **`Ostris_DI16 + 20.44 KB` `6-gon` Leaf (`1.39 ms`)** | `+20.4 KB` | `+1.39` | **`26.87 (+0.36)`** | **`18.02 (+0.89)`** | `0.328` | `24.59 dB` | `4.707` (`Toggle-OFF=0.0`) |

### Three Honest `S=0` Catches Observed Directly in Visual QA
1. **`SDXL_VAE` (`3_SDXL_VAE`, solid black column in QA PNG):** `stabilityai/sdxl-vae` overflowed in `fp16` (`NaN -> black 0`, `5.29 dB`, `0.0` HF energy); requires `fp32` (excluded from comparisons above).
2. **`20.4 KB` MSE Graft Denoise-vs-Blur Tradeoff (`5_Flux2+AtlasLeaf`, `6_DI16+AtlasLeaf`):** Training the `20.4 KB` `6-gon` wavelet leaf with deterministic L1/MSE regression in `2.6–3.4 s` improved PSNR (`+0.16` / `+0.36 dB`) and `HF Lap PSNR` (`+0.51` / `+0.89 dB`, `Toggle-OFF = 0.0`) by cleaning VAE ringing, **but** attenuated high-frequency energy (`0.993 -> 0.739` on `Flux2`, `0.711 -> 0.328` on `Ostris DI16`) — directly confirming why HF grafts require categorical 4-pass diphthong sampling rather than MSE regression.
3. **`Path B2` Frozen `Qwen3.5-0.8B` Alignment (`Plato's Key` — coined by Stanford Hazy Research):** Skipped in this benchmark run because optional `$QWEN_MODEL_DIR` (`Qwen3.5-0.8B`) weights were not mounted on the benchmark host.
4. **Notable External Contrast:** Ostris's `0.166 bpd` discrete FSQ tokenizer (`26.9 ms/512`, `26.50 dB`) beat the `1.17 GB` `MiniMax H3 Image VAE` (`577.6 ms/512`, `25.85 dB`) by `+0.65 dB` at `21.4x` lower latency.

---

## 3. Visual Evidence Gallery: Framer's 4-Mat Dicke Switch, Sovereign Artist Packs, & Curve-Manifold Hinges

### A. Framer's 4-Mat Tunable Dicke Switch Inside Exact $\ker(\text{LL})$ (`VD-T3`)
![Framer's 4-Mat Tunable Dicke Switch Inside Exact ker(LL)](results/framers_4mat_dicke_switch_qa.png)
*All 8 tiles share the exact same pre-downcast coarse viewing-distance anchor `LL` (`max drift <= 2.22e-16`, `Toggle-OFF = 0.0`) while sweeping warm ochre linen, opposite-polarity Dicke flip, cool cerulean weave, Seurat diagonal opponent stipple, chiaroscuro relief, and 4-mat barycenter blends (`0.43–2.22 MacAdam JND`).*

### B. Live Cross-Hardware 4-Pass Visual Diphthongs & Sovereign `<47 KB` Artist Packs (`W10-21C v2`, RTX 4090 + V100 `sm_70`)
![Live RTX 4090 4-Pass Visual Diphthongs and Sovereign Artist Packs](results/w10_21c_v2_visual_diphthongs_qa.png)
*Matched `sm_70` V100 replication ([`results/w10_21c_v2_visual_diphthongs_v100.json`](results/w10_21c_v2_visual_diphthongs_v100.json), [`results/w10_21c_v2_visual_diphthongs_v100_qa.png`](results/w10_21c_v2_visual_diphthongs_v100_qa.png)): `1-Shot` (`3.7527 bpd`, `JSD=0.02001`) -> `4-Pass` (`3.5545 bpd`, `JSD=0.00984`) -> `+Layer-0 VL/EZW` (`3.5038 bpd`, `JSD=0.00898`, `2.23x` lower); `3/3` sovereign `<47 KB` packs win unseen Right-Half `bpd` (`-0.0720`, `-0.0201`, `-0.0301 bpd`; `-38.3%` stone JSD, `-68.6%` parrot JSD, `Toggle-OFF = 0.0`, honest `kodim21` seam JSD `0.00364 -> 0.00591`).*

### C. Curve-Manifold Style Diphthongs, `2.5D` Impasto Raking Light, & Percussive Palette-Knife Hinges (`W10-21D`, RTX 4090)
![Curve-Manifold Style Diphthongs, 2.5D Impasto Normals, and Palette-Knife Hinges](results/w10_21d_curve_diphthongs_percussion_qa.png)
*Source: [`results/w10_21d_curve_diphthongs_percussion_4090.json`](results/w10_21d_curve_diphthongs_percussion_4090.json). Top row: Naive linear fade (`B1`) collapses into gray-brown mud (`sat_p10 = 0.0691`) while the percussive palette-knife hinge (`B2`) preserves `0.5049` (`7.31x` less mud) and cuts near-seam brushstroke orientation error `-35.4%` (`0.4121 -> 0.2662`); `B3–B5` show `2.5D` impasto stonework normals relit left vs right (`0.0533` L1 vs `0.0` flat pixels). Bottom row: adding 8 zero-weight causal curve channels (`C3`, `C5`) wins `5/5` geometric structure metrics (`+0.118 dB`, `-4.5%` brushstroke angle err, `-6.2%` coherence err; honest `+0.0052 bpd` split). Acoustic Part A (`44.1 kHz` `Flute -> Brass -> Oboe+Bassoon`) shows metered percussion wraps zero out pitched inter-manifold overlap (`0.01833 -> 0.00000`) and avoid 1-bit `"x"` click glare (`crest 6.014 -> 3.729`, `48x` DOF erasure), while broadband shimmer raises raw transient roughness (`0.01022 -> 0.01719`).*

---

## 4. Mechanism: The Shared Pixel-Linguistic Bundle & Pre-Downcast $\ker(\text{LL})$ Dicke Switch

A phonetic diphthong is a local contextual formant glide `(F1(t), F2(t)) -> (F1(t+1), F2(t+1))`; a **visual diphthong** is the exact 2D spatial-chromatic analogue $P(\text{HF}(y,x) \mid \text{LL}_{\text{local}}, \text{HF}_{\text{nbrs}}, Y \to C_o \to C_g)$. Operating in continuous float64 **before** 8-bit sRGB downcast keeps:

$$I_{\text{plausible}}(\mathbf{w}, \sigma) = \mathcal{W}^{-1}\!\Big(\underbrace{\text{LL}(I_{\text{anchor}})}_{\text{fixed viewing-distance anchor}}, \; \Pi_{\text{L0}}\!\Big(\text{HF}(I_{\text{anchor}}) + \sigma \sum_{k=1}^{4} w_k \, \Delta\text{HF}_k\Big)\Big), \qquad \sum_{k=1}^{4} w_k = 1, \; w_k \ge 0, \; \sigma \in [-1, +1]$$

with $\|\text{LL}(I_{\text{plausible}}) - \text{LL}(I_{\text{anchor}})\|_{\infty} \le 2.22 \times 10^{-16}$ and `Toggle-OFF = 0.0`.

---

## 5. Reproduce & Verify Locally

**Reference CPU Environment (`VD-T1..VD-T4`):** Measured on `AMD Ryzen 9 5900XT 16-Core Processor` (`16C/32T`, `62 GiB` host RAM, Ubuntu 24.04 Linux `6.8.0-149-generic`, Python `3.12.3`, NumPy `2.4.2`): `experiments/run_pvft_visual_diphthongs.py` completes in `0.38 s` internal (`0.49 s` process wall; archived JSON `0.40 s`) with `80.1 MiB` (`82,036 KiB`) peak RSS. GPU runs in `results/w10_21*.json` record their exact silicon (`NVIDIA RTX PRO 6000 Blackwell Workstation Edition` `97,887 MiB` VRAM, `NVIDIA GeForce RTX 4090`, and `Tesla V100 sm_70`); `Atlas Reverse 15M` latency was measured at `0.66 ms` per `32x32` patch on RTX 4090 (`512x512` single-pass latency unmeasured).

```bash
python3 -B experiments/run_pvft_visual_diphthongs.py \
  --kodak-dir /tmp/kodak24 \
  --w10-21c-v2-json results/w10_21c_v2_visual_diphthongs_4090.json \
  --out-json results/pvft_visual_diphthongs_01.json \
  --out-png results/framers_4mat_dicke_switch_qa.png

python3 -B -W error verify_visual_diphthongs.py --strict-sums
```

## 6. What This Does NOT Claim
- Every atomic mathematical/optical/art-theory primitive is pre-2009 prior art credited in [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md); `"Plato's Key"` was coined by Stanford Hazy Research.
- `W10-21A/C/D` train on `32x32` patches of `Kodak24` (`18` train / `6` unseen test), not a full `1024x1024` text-to-image foundation model.
## Hardened Native-`1x` Residual Lattice Gate (`W10-22E v2`, `Toggle-OFF = 0.0`)

`visual_diphthongs/residual_lattice_gate.py` provides both a zero-parameter NumPy QA/CI gate (`residual_lattice_gate_np`) and a differentiable PyTorch QAT regularizer (`residual_lattice_loss_torch`) operating strictly on native-`1x` intervention residuals $\Delta x = T(x) - x_{\text{base}}$ with a clean Hann window, full 2D Nyquist coverage (`r in [0.10, 0.715]` + self-conjugate `P[0,0]`), 4-fold symmetry $\min(W(u,v), W(u,-v))$, and companion 1D axial-comb witness (`results/w10_22e_v2_native_nyquist_lattice_gate.json`):

- **Kodak24 (`24` faithful blur restorations including shutters/bricks/fences vs `96` subtle `3/255` checkerboards across strides `2, 3, 4, 6`):** **`AUROC = 0.9900`** (`s2 = 1.0000`, `s3 = 1.0000`, `s4 = 0.9965`, `s6 = 0.9635`); `z_axial` catches 1D scanline banding at **`AUROC = 0.9557`**.
- **All `7` real VAEs (`W10-21E v1` vs `v2` at native `1x` pixels):** `7/7` clean `v2` keys pass `z_4fold < 20.0` (`max = 16.1`), separating `wan_alpha_v2_vae_rgb` parrot-cheek checkerboard `305.81 -> 13.69` (**`22.34x`**).
- **Honest `S = 0` kills recorded in `v1 -> v2`:** pixel-space smooth masking before FFT (convolved sharp edges into fake sidelobes), `r <= 0.48` cutoff (missed stride-2 Nyquist corner), and running on `3x` nearest-neighbor QA thumbnails (injected fake `(1/3,1/3)` grid spikes).

- `certifies_zero_unknowns: false`.
