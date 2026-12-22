# Acknowledgements & Prior-Art First-Finder Lineage

Every atomic mathematical, physical, artistic, and linguistic primitive combined in `Atlas3DSS/visual-diphthongs` descends from earlier first finders. We credit both pre-2009 foundational ancestors and contemporary open builders explicitly.

## 1. Pre-2009 Foundational Ancestors (First Finders)

### Color Science, Color-Space Geometry, Metamers & Tetrachromacy
- **Bernhard Riemann (1854)** & **Hermann von Helmholtz (1867):** Non-Euclidean perceptual color manifold metric foundations.
- **Ewald Hering (1878):** Opponent-color visual processing (`Luma`, `Red-Green`, `Yellow-Blue`).
- **Erwin Schrödinger (1920):** Riemannian differential geometry of perceptual color space (*Annalen der Physik*).
- **CIE (1931)** & **David L. MacAdam (1942):** Chromaticity coordinates and local anisotropic Just-Noticeable-Difference (`JND`) ellipses.
- **Jan Morovic & M. Ronnier Luo (1997):** Hue-preserving gamut mapping and physical clipping constraints.
- **Jan Koenderink (2010)**, **Gabriele Jordan, Samir Deeb, Jenny Bosten & J. D. Mollon (2010)**, **Jeremy Freeman & Eero P. Simoncelli (2011):** Color manifold topology, human tetrachromacy, and ventral-stream V2 visual metamers.

### Classical Art Theory, Subtractive Pigment Blending & Optical Mixing
- **Leonardo da Vinci** & **Caravaggio:** Value-first *chiaroscuro* luminance hierarchy and atmospheric perspective.
- **Michel Eugène Chevreul (1839):** *De la loi du contraste simultané des couleurs* (simultaneous opponent edge contrast).
- **Georges Seurat & Paul Signac (1880s):** *Divisionism* / *Pointillism* — deliberate high-frequency optical mixing inside the viewing-distance nullspace $\ker(L_{\text{view}})$.
- **Paul Kubelka & Franz Munk (1931):** Two-flux subtractive pigment scattering equations ($K/S = (1-R)^2/(2R)$).
- **Josef Albers (1963):** *Interaction of Color* — local contextual relativity of perceived color transitions.

### Ophthalmologic, Polarimetric & Optical Controls
- **Étienne-Louis Malus (1809):** Cosine-squared polarization law and polarizer idempotence.
- **George Gabriel Stokes (1852):** Four-component `(I, Q, U, V)` polarization state vector and physical realizability cone $I^2 \ge Q^2 + U^2 + V^2$.
- **Frits Zernike (1934/1942):** Phase-contrast optics and small-phase boundaries.
- **Hans Mueller (1943):** `4x4` depolarizing Stokes transfer matrices.
- **Hendrik Bode (1945):** Sensitivity conservation (waterbed integral).
- **S. Pancharatnam (1956):** Geometric holonomy phase on the Poincaré sphere.

### Wavelets, Bijective Lifting, Texture Adjacency, Structure Tensors & Compression
- **Claude E. Shannon (1948):** Source entropy and rate-distortion theory.
- **Bela Julesz (1962, 1981):** Preattentive texture statistics and elemental *textons*.
- **Reinier Plomp & Willem J. M. Levelt (1965)** & **William A. Sethares (1993):** Critical-band sensory dissonance / harmonic roughness kernels.
- **Robert M. Haralick (1973):** Gray-Level Co-occurrence Matrix (`GLCM`) spatial transition statistics.
- **Richard M. Stallman & Gerald Jay Sussman (1977):** Dependency-directed nogood exclusion constraints.
- **John G. Cleary & Ian H. Witten (1984):** Prediction by Partial Matching (`PPM`) exact local `n`-gram context tables.
- **Josef Bigun & Gösta H. Granlund (1987)** & **Hans Knutsson (1989):** Local orientation structure tensors for anisotropic directional flow.
- **J. H. Conway & N. J. A. Sloane (1988):** Low-bit hexagonal/2D lattice quantization.
- **William H. R. Equitz & Thomas M. Cover (1991):** Successive refinement of information.
- **Jerome M. Shapiro (1993):** Embedded Zerotrees of Wavelet Coefficients (`EZW`).
- **Marcelo J. Weinberger, Gadiel Seroussi & Guillermo Sapiro (1996/2000):** `LOCO-I` / `JPEG-LS` lossless image compression baseline.
- **Wim Sweldens (1996)** & **Calderbank, Daubechies, Sweldens & Yeo (1998):** Integer-to-integer lifting scheme (`CDF 5/3` exact bijection).
- **Alexei A. Efros & Thomas K. Leung (1999):** Non-parametric local-neighborhood texture synthesis.
- **Javier Portilla & Eero P. Simoncelli (2000):** Parametric texture synthesis via joint multi-scale wavelet statistics.
- **Henrique S. Malvar & Gary J. Sullivan (2003):** Reversible integer `YCoCg-R` color transform.

### Linguistics, Acoustic Phonetics & Geertzian Anthropology
- **Clifford Geertz (1973):** *The Interpretation of Cultures* — thick description preserving local particularity rather than flattening to universals.
- **William Labov (2001, 2006)**, **Felicity Cox & Sallyanne Palethorpe (2007)**, **Jonathan Harrington (2006):** Acoustic-phonetic vowel-glide diphthong formant trajectories across regional English dialects.

## 2. Contemporary Builders & Baselines Credited at Point of Use
- **Stanford Hazy Research:** Coined the `"Plato's Key"` terminology referenced in alignment baselines.
- **Ostris (`@ostrisai`):** Open pixel-space autoregressive & unordered MaskGIT tokenizer experiments (`ostris/ostris_mgit_preview`, `ostris/ostris_tokenizer_di16_v1`) that sparked the lossless pixel-space high-frequency investigation.
- **Black Forest Labs (`Flux2_VAE`), Alibaba Qwen (`Qwen-Image 2.1 VAE`), MiniMax (`H3 Image VAE`), Stability AI (`SDXL VAE`):** External frozen VAE baselines benchmarked verbatim on unseen `Kodak24` in `W10-21B`.
- **Ryan Kim:** State/Prediction tower separation inspiring our `0`-Pred-KV high-frequency architecture.
- **Eastman Kodak Company:** Public lossless `Kodak24` image benchmark (`kodim01.png`–`kodim24.png`).
