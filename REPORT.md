# Technical Report (v2): JWST z > 14.44 Multi-Survey Medium-Band Audit, Stage-2 UNRELIABLE_BIAS Forensics, and Illustrative List-Level Bounds

**Program / Hunt:** Wave 8 Front 25 (R2 Closure) - SkyDex `/hunt: redshift-frontier-z14` (Rohan Naidu)  
**Date Frozen:** 2026-12-19 UTC  
**Overall Classification (`DISCOVERY_CLASSIFICATION_SCALE.md` v1.0):** **`B · E1 · [NULL]`**  
*(Component tiers: `DQ = 4194308` Hazard = **`A · E2 · [INFRA]`**; `COSMOS_84213` = **`B · E2 · [NULL]`**; `MIRAGE MIDIS` Audit = **`B · E2 · [NULL]`**; `3 MINERVA Refutations` = **`B · E1 · [NULL]`**; `3-Frontier List-Level Null & Illustrative UVLF` = **`B · E1 · [NULL]`**; `UDS-81105` = **`B · E1 · [OBJ]`**.)*

---

## 1. Prior Work, Scope Boundaries, and Gate V0+++ Provenance

A live Gate V0+++ audit (`inputs/gate_v0_receipt.json`) and independent R1 cross-check against `SkyDex main` (`7,701` Markdown/CSV files plus open PRs), `DJA NIRSpec v4.4` (`80,367` spectra), `arXiv` (`2025-2026`), `Zenodo`, and `NASA/IPAC NED` established the exact boundaries of prior work under `/hunt: redshift-frontier-z14`:

- **Five Prior SkyDex Submissions Explicitly Credited:**
  1. **Derek Gathright (2026, `@derek`, `jwst-published-z14-candidates-audit`):** Audited 32 published `z > 14.5` candidates; ruled out `COSMOS_35731`, weakened `COSMOS_84213` and `COSMOS_107923`, and marked `COSMOS_118438` and the four `MIDIS` targets untestable.
  2. **Joshua Wolk (2026, `@woshuajolk`, `jwst-38-fields-z14-frontier-null`):** Searched 27 DJA v7 broadband fields (explicitly including broadband `PRIMER`) + 11 VENUS clusters + 80,367 NIRSpec spectra (`0` new `z > 14.44` survivors).
  3. **`@SinatrasC` & Paradigma Discovery Well (`jwst-dja-roman-p1084-z14-frontier-null`, `jwst-venus12-disjoint-z14-frontier-null`):** Searched 11 disjoint DJA fields + Roman 1084 + 12 disjoint VENUS clusters (`0` new `z > 14.44` survivors). Neither cluster list includes `MS 0451-0305`.
  4. **Wilson Ching Wai Fung (`@wilsoncwfung`, `roman-1023-8band-f213-z15-frontier-null`):** Eight-band Roman `PID 1023` frontier null.
- **Additional Archival & Literature Credits:**
  - `Castellano et al. (2025, arXiv:2504.05893v2)` already favored lower-redshift solutions for `COSMOS_84213` and `COSMOS_118438`; `PID 7814 MINERVA` adds the first 8-medium-band spectrophotometric test.
  - `CAPERS` (`Donnan et al., arXiv:2610.12322`) reports `COSMOS-39810` at `z = 3.66` (`DJA v4.4` `z_best = 3.653535` at `0.019"` from `COSMOS_35731`; `z = 5.23499` at `0.486"` NE of `COSMOS_107923`; nearest DJA v4.4 spectrum to `COSMOS_84213` is `3.075"` away; none within `10"` of `COSMOS_118438`, `UDS-81105`, the four `MIDIS` targets, or `MS0451_LW_1335/1352`).
  - `Singh (2026, doi:10.5281/zenodo.19394042)` catalogs 4,547 `MS 0451-0305` entries, with nearest catalog entries `51"` and `38"` from `MS0451_LW_1335` and `MS0451_LW_1352`.
  - `Almal, Biswas & Wadadekar (2026, arXiv:2611.35791)` catalog `UDS-81105` as `ID 1174089` (`0.020"` from PRIMER centroid, `z_phot = 0.537`, prior `0-15`, no spectrum).
  - Benchmark controls explicitly credited: `JADES-GS-z14-0` (`Carniani et al. 2024`, `z_spec = 14.32`; `Schouws et al. 2025`, `z = 14.1793`), `MoM-z14` (`Naidu et al. 2025`, `z_spec = 14.44`), `CEERS-93316` (`Arrabal Haro et al. 2023`, `z_spec = 4.91`), `Capotauro` (`Gandolfi et al. 2025`, `arXiv:2509.01664`, `z ~ 32` proposal; `Liu et al. 2026`, `arXiv:2608.07461`, proper motion).

**Scope of Priority Claim:** Within the checked `arXiv`, `Zenodo`, `DJA v4.4`, `NED`, and `SkyDex` archives (`2026-12-19`), we find no prior equivalent `PID 7814 MINERVA` 8-medium-band refutation of `COSMOS_84213/107923/118438`, Dec-2026 `PID 10202 MIRAGE` epoch comparison of `MIDIS-z17/z25`, or Stage-2 `DQ = 4194308` fixed-PA `MS 0451-0305` artifact report. Priority claims are limited strictly to these executed tests.

---

## 2. Methodology: Exact `9x9` Fractional Photometry, Un-Rotated Per-Mosaic Measurement & Extended Competing Models

### 2.1 Photometry (`code/aperture_engine.py`)
- **Flux Calibration:** Calibrated JWST `MJy/sr` pixels (`PHOTMJSR` already applied) are converted to `nJy/pixel` via `PIXAR_SR * 1e15`.
- **Aperture & Sky:** Every frozen cutout (both Stage-3 `_i2d.fits` mosaics and Stage-2 `_cal.fits` dithers) is measured directly in `reproduce_all.py` with an exact **`9x9` oversampled fractional circular aperture** of diameter `0.28"` (`r = 0.14"`) and a `2.5 sigma`-clipped local sky annulus spanning **`0.40-0.75"`**.
- **Un-Rotated Per-Mosaic Measurement:** `MINERVA` COSMOS visits `o003` (`PA ~ +107.9 deg`) and `o004` (`PA ~ -68.1 deg`) have a `176 deg` relative rotation. Rather than stacking by raw pixel index, `reproduce_all.py` measures each individual mosaic separately at its exact sub-pixel WCS center and combines fluxes by inverse variance (while Figure 1 reprojects each mosaic onto a common North-up, East-left grid via exact affine WCS `CD` transformation before visual stacking).
- **Empirical Blank-Aperture MAD Noise (Mosaics & Stage-2 `_cal.fits`):** Aperture uncertainties are estimated directly from clean, source-masked, non-overlapping `0.28"` fractional blank-sky apertures (`1.4826 * MAD`) on every mosaic AND every Stage-2 `_cal.fits` cutout (eliminating R1's Stage-2 `sqrt(N)` formula). On Stage-2 cutouts, central-aperture `DO_NOT_USE (bit 0)` pixels are flagged explicitly (`has_central_dnu`) and masked from sky/blank-aperture statistics.
- **Point-Source Encircled Energy (`EE`) Check:** Because raw `0.28"` apertures lack PSF matching, we also compute and report alternate fits corrected by official STScI JDox NIRCam `r = 0.14"` point-source encircled energies (`inputs/nircam_ee_r014.json`, `0.77` at `F090W` to `0.45` at `F460M`).

### 2.2 Three-Family Competing-Model SED Fitter (`code/sed_engine.py`)
- **High-z LBGs:** Analytic approximation to Inoue et al. (2014) IGM attenuation + exact atomic-physics Lorentzian Lyman-alpha DLA damping wings (`log N_HI in {0, 21.5, 22.3}`), UV slopes `beta in [-2.8, -0.8]`, covering `z = 10.0-24.0` for standard frontier searches and extended to **`z = 36.0`** for ultra-red controls (`Capotauro`).
- **Low-z Interlopers:** Five physical templates (`SB_modEL`, `EELG_ext`, `EELG_ult`, `PSB_Balm`, `Quies_4k`) over `z = 0.2-9.5` (with explicit `z = 1.0-8.0` restriction cross-checked on every target) and Calzetti et al. (2000) dust `A_V in [0, 6.0]`.
- **Ultra-Cool Brown Dwarfs:** `T_eff = 350-2600 K` with `H2O/CH4/CO` absorption bands.
- **Metrics:** Nonnegative amplitude minimization with a `5%` systematic floor in quadrature yields `Delta = chi^2_min(low-z) - chi^2_min(LBG, z >= 14.5)` (reporting BOTH unrestricted `z >= 10` and threshold `z >= 14.5` minima). Note that `P(z > 14.5)` normalizes galaxy profile likelihoods (excluding brown dwarfs) and is sensitive to redshift-grid choices.

### 2.3 Validation on Four Real-Pixel Benchmark Controls (Figure 2, Panels A-D)

| Control | Reference & True Nature | Bands | `z_hi` Unrest (`chi^2`) | `z_hi >= 14.5` (`chi^2`) | `z_lo` (`chi^2`) | BD (`chi^2`) | `Delta (lo - hi)` / `Delta (lo - 14.5)` | Outcome |
|---|---|---:|---|---|---|---|---|---|
| **`JADES-GS-z14-0`** | Carniani+24 (`14.32`), Schouws+25 (`14.1793`) | 14 | `13.9 (18.07)` | `14.5 (21.00)` | `3.7 (95.75)` | `449.97` | **`+77.68`** / **`+74.74`** | **PASS** (below `z = 14.5`) |
| **`MoM-z14`** | Naidu+25 (`z_spec = 14.44`) | 16 | `15.9 (12.48)` | `15.9 (12.48)` | `4.2 (18.35)` | `62.07` | **`+5.88`** (`P = 0.824`) | **PASS** (16b w/ un-rotated MINERVA) |
| **`CEERS-93316`** | Arrabal Haro+23 (`z_spec = 4.91` EELG) | 7 | `15.9 (7.64)` | `15.9 (7.64)` | `4.9 (9.19)` | `118.09` | **`+1.55 << 16`** (`P = 0.953`, `F150W = +2.2s`) | **REJECT** (shows why `P` alone fails!) |
| **`Capotauro`** | Gandolfi+25 (`z ~ 32`), Liu+26 (proper motion) | 13 | **`32.0 (12.74)`** | **`32.0 (12.74)`** | `7.7 (12.28)` | `13.52` | `-0.46` (`LBG vs BD` = `-0.77`) | **DEGENERATE** (needs proper motion!) |

Extending the LBG grid to `z = 36` cleanly reproduces Astra R1's finding on `Capotauro`: an ultra-high-z `z = 32.0` LBG (`chi^2 = 12.74`) fits as well as the `350 K` brown dwarf (`13.52`) and dusty `z = 7.7` galaxy (`12.28`) in photometry alone; R1's `"6.9 sigma BD"` claim is fully withdrawn, crediting `Liu et al. (2026)` proper motion for Galactic confirmation.

---

## 3. Result 1: JWST 3.0 `DQ = 4194308 (UNRELIABLE_BIAS + JUMP_DET)` Fixed-PA Pipeline Hazard (`A · E2 · [INFRA]`, Figure 2 Panels E-H)

Across five fixed-PA (`PA_V3 ~ 68.91 deg`) `PID 5058` visits in `MS 0451-0305` and all three LW filters (`F277W/F356W/F444W`), two bright (`m_LW = 26.7 AB`) fake LW dropouts (`MS0451_LW_1335`: fake `z = 19.4, dChi2 = +25.3`; `MS0451_LW_1352`: fake `z = 16.9, dChi2 = +17.6`) recur in **`30/30` detector measurements** on `NRCBLONG` dither 3 at zero-based detector pixels **`(31, 1554)`** and **`(79, 715)`** (both outside `VENUS GO-6882 o022`).

Full-precision `float32` SCI and `uint32` DQ stamps frozen verbatim from `jw05058001001_03101_00003_nrcblong_cal.fits` (`inputs/ms0451_unreliable_bias_forensics.npz`) establish the exact detector mechanism:
- **`MS0451_LW_1335` `(31, 1554)`:** Center SCI = **`0.885356 MJy/sr`** on ring background `0.109816 MJy/sr`, native `3x3` peak concentration **`p3 = 0.9001`**, center **`DQ = 4194308`**.
- **`MS0451_LW_1352` `(79, 715)`:** Center SCI = **`0.624061 MJy/sr`** on ring background `0.109804 MJy/sr`, native `3x3` peak concentration **`p3 = 0.8599`**, center **`DQ = 4194308`**.
- **Official JWST 3.0 Bitmask Decoding:** **`4194308 = 4194304 (bit 22: UNRELIABLE_BIAS) + 4 (bit 2: JUMP_DET)`**, while **`WARM (4096 = bit 12) = 0`** and **`DO_NOT_USE (1 = bit 0) = 0`**.

Because `DO_NOT_USE` is clear and fixed-PA visits repeatedly place these edge pixels inside a 1-dither module-gap strip (`lw_wht_rel = 0.331, 0.325`), Stage-3 outlier rejection cannot clip them across dithers, and SW detectors have different chip-gap geometry -- fabricating `5/5`-epoch `m = 26.7 AB` LW dropouts. We withdraw R1's thermal/"warm pixel" diagnosis and withdraw any blanket bit-22 veto pending clean-source completeness-loss tests; instead we recommend requiring multi-dither weight coverage (`lw_wht_rel >= 0.50`) plus mandatory Stage-2 `SCI+DQ` inspection on single-dither edge strips.

---

## 4. Result 2: Un-Rotated Per-Mosaic `PID 7814 MINERVA` 8-Medium-Band & Stage-2 Audit (Figure 1, `outputs/minerva_refutation_table.csv`)

All fluxes, Stage-2 blank-aperture MAD errors, `DO_NOT_USE` clean-aperture counts, and verdicts below are computed dynamically in `reproduce_all.py`:

| Target | `z_pub` | Band (Raw `9x9` S/N) | Stage-2 All / Clean (no-DNU) | Clean Flux (`nJy`, `p3_med`) | `z_hi` Unrest (`chi^2`) / `>=14.5` (`chi^2`) | `z_lo` (`chi^2`) | `Delta` Raw / `EE` / LOO-no-spike | `P(>14.5)` | Tier & Dynamic Verdict |
|---|---:|---|---|---|---|---|---:|---:|---|
| **`MoM-z14`** | 14.44 | Smooth `F210-360M` | N/A | N/A | `13.7 (7.27)` / `14.5 (7.64)` | `3.8 (8.96)` | `+1.32` / `+0.43` / -- | `0.406` | `CONFIRMED_POS_CONTROL` (`16b: +5.88`) |
| **`COSMOS_35731`** | 15.9 | `F300M (+9.40s)` | `19/19` / **`7/7`** | `28.56 +/- 3.52` (`0.308`) | `19.9 (15.43)` / `19.9 (15.43)` | **`3.5`** (`5.52`) | **`-9.91`** / `-8.65` / `-2.82` | `0.017` | `VALIDATED_LOWZ_NIRSPEC` (`z_spec = 3.6535`) |
| **`COSMOS_84213`** | 15.6 | `F250M (+5.26s)` | `11/12` / **`8/9`** | `22.83 +/- 4.48` (`0.338`) | `13.1 (17.02)` / `17.7 (17.36)` | **`2.8`** (`2.39`) | **`-14.98`** / **`-13.93`** / `-4.22` | **`0.005`** | **`B · E2 · [NULL]`** (`LOWZ_PREFERRED_MULTI_DITHER`) |
| **`COSMOS_107923`** | 16.3 | `F300M (+10.88s)` | `6/6` / **`3/3`** | `35.65 +/- 5.04` (`0.267`) | `20.1 (9.79)` / `20.1 (9.79)` | `5.4` (`0.44`) | **`-9.35`** / `-6.75` / **`-0.34`** | `0.032` | **`B · E1 · [NULL]`** (`HIGHZ_DISFAVORED_PENDING_SPEC`) |
| **`COSMOS_118438`** | 17.1 | `F300M (+3.23s)` | `3/3` / **`1/1`** | `21.72 +/- 8.21` (`0.268`) | **`10.0 (11.66)`** / **`14.5 (15.62)`** | `3.8` (`8.62`) | **`-7.00`** / `-6.57` / `-4.02` | `0.128` | **`B · E1 · [NULL]`** (`HIGHZ_DISFAVORED_PENDING_SPEC`) |

- **Target-Level Qualifications:**
  - **`COSMOS_84213` (`B · E2 · [NULL]`):** Strongest low-z preference (`Delta = -14.98` raw, `-13.93` EE-corrected, `8/9` clean positive Stage-2 dithers, still `-4.22` removing `F250M`). Exact emission-line identification remains open pending spectroscopy.
  - **`COSMOS_107923` (`B · E1 · [NULL]`):** Brightest in-aperture `F300M` pixel is offset **`0.119" NE`** (`dE = +0.107"`, `dN = +0.050"`), with extended structure and a second peak `0.166" SSW`; removing `F300M` reduces `Delta` to `-0.34`. We withdraw R1's claims of exact alignment, `[O III]` line identity, and a physical merger with the `0.486"` NE `z = 5.235` neighbor pending resolved spectroscopy.
  - **`COSMOS_118438` (`B · E1 · [NULL]`):** High-z is disfavored (`Delta = -7.00` relative to `z = 14.5` `chi^2 = 15.619`; unrestricted `z = 10.0` gives `11.658`). Two of three Stage-2 apertures contain `DO_NOT_USE` pixels, leaving **`1`** complete clean fractional aperture (`21.72 +/- 8.21 nJy`), and three positive signs alone have probability `1/8` under symmetric noise.

---

## 5. Result 3: Dec-2026 `PID 10202 MIRAGE` Pixel-Level Audit of `MIDIS-z17/z25` (`B · E2 · [NULL]`, Figure 3 Panels A-B)

Re-measured directly from all `30/30` frozen per-visit `MIRAGE` cutouts (`9x9` fractional `0.28"` raw apertures; aperture corrections must match Perez-Gonzalez et al. 2025 Table 2 before interpreting small flux differences):

| Target | `z_pub` | Table 2 `F444W` (`AB` / `nJy`) | `MIRAGE` `F444W` Raw `0.28"` (`nJy`, S/N) | `MIRAGE` 5-sig `AB` | Tension (`sigma`) | `MIRAGE` Blue Stack | Notes |
|---|---:|---|---|---:|---:|---:|---|
| **`MIDIS-z17-1`** | 18.4 | `31.19` (`1.213`) | `+1.46 +/- 0.74` (`+1.95s`) | `29.97` | `+0.32` | `-2.28s` | `o005/o009` split: **`+2.34 +/- 0.89`** vs **`-0.62 +/- 1.36 nJy`**; `o006 F356W` saturated peak at **`0.326" SE`** (`jw10202006001_06101_00001_nrcblong_cal.fits`) |
| **`MIDIS-z17-2`** | 17.4 | `31.52` (`0.895`) | `+0.64 +/- 0.65` (`+0.99s`) | `30.13` | `-0.39` | `-2.10s` | Consistent; published flux below `MIRAGE` 3-sigma depth |
| **`MIDIS-z17-3`** | 17.3 | `31.41` (`0.991`) | `-1.83 +/- 1.71` (`-1.06s`) | `29.07` | `-1.64` | `-0.64s` | Consistent (`29.22 AB` in Table 2 is **`F277W`**, not `F444W`) |
| **`MIDIS-z25-1`** | 25.7 | `30.60` (`2.089`) | `+1.16 +/- 0.56` (`+2.06s`) | `30.27` | `-1.25` | `+1.42s` | Consistent; diffraction spike crosses `F200W` |

We explicitly withdraw R1's `"confirmation"` wording and `"0.20" SW hot pixel"` label on `MIDIS-z17-1` (corrected to the verified `0.326" SE` saturated peak in `o006 F356W` and transparent `o005/o009` epoch split).

---

## 6. Result 4: Dynamic Three-Frontier List-Level Search, `UDS-81105` (`B · E1 · [OBJ]`), and Illustrative UVLF Bounds (`B · E1 · [NULL]`, Figure 3C-D & Figure 4)

### 6.1 Dynamic Re-Fitting of All Three Candidate Lists (`reproduce_all.py`)
1. **`MINERVA x PRIMER` (`74/74` pre-candidates frozen, `58` audited in MINERVA, `55` with 16 bands; broadband PRIMER credited to Wolk 2026):** Dynamically re-fitting all `58` rows recovers `MoM-z14` (`#2`, `Delta = +8.03, P = 0.919`), while `#1` `UDS-81105` (`Delta = +11.82, P = 0.669`) fails the joint `P >= 0.85` cut before re-measurement; **`0` new objects pass `(Delta >= 8, P >= 0.85)` or `(Delta >= 16, P >= 0.95)`**.
2. **`MS 0451-0305` (`17.0 ks` 10-band, `99/99` rows frozen -> `85` after `wht_rel >= 0.50` & excluding `1335/1352`):** Max `Delta = +3.65` (`MS0451_LW_3708`); **`0` survivors**.
3. **`MIRAGE` Dec 2026 (`231/231` rows frozen, `11` with all 7 bands; `POS = 11,343` vs `NEG = 3`):** Max `Delta = +1.65` (`MIRAGE_LW_9246`); **`0` survivors**.

### 6.2 `UDS-81105` Coordinate & Model-Dependence Forensics (`B · E1 · [OBJ]`, Figure 3C-D)
- Evaluating the 16 frozen real-pixel cutouts (`F410M` explicitly tagged `PRIMER`) at the exact reported `(34.433302, -5.090253)` drops `F210M` from `40.92` to `26.37 nJy`, flipping `Delta` to **`-3.97`** (`-1.47` for `z = 1-8`) with 6-band blue stack **`+2.61 sigma`** (vs `Delta = +8.54`, blue `+1.34 sigma` at the `0.12"`-shifted `(34.43330, -5.09022)` coordinate).
- Stage-2 `F182M` blank-aperture MAD measurements give `2/3` clean no-DNU dithers with inverse-variance mean **`+10.74 +/- 10.91 nJy`** (`+0.98 sigma`, inconclusive; R1's `z <= 14.8` ceiling is withdrawn).
- `Almal, Biswas & Wadadekar (2026, arXiv:2611.35791)` catalog this source as `ID 1174089` (`0.020"` offset, `z_phot = 0.537`, prior `0-15`); refitting their exact 16 fluxes with our fitter yields `Delta = +6.32` (`P = 0.726`). We retain `UDS-81105` strictly as a **model-dependent follow-up candidate (`B · E1 · [OBJ]`)**.

### 6.3 Illustrative List-Level 95% CL UVLF Bounds (Figure 4, `outputs/uvlf_upper_limits_illustrative.csv`)
Using measured weight-map areas (`MINERVA x PRIMER` empirical `58/74` overlap = `296.27 arcmin^2` of `378.0 arcmin^2` DJA footprint [o001-o004 8-band header polygons span `518.43 arcmin^2` before PRIMER/depth masks]; `MS 0451 wht >= 0.50` = `9.185 arcmin^2`; `MIRAGE` 3-LW-band overlap = `1.588 arcmin^2` of `18.69 arcmin^2` multi-day), exact comoving shell-volume weighting of unrounded flux-level recoveries across `z = 14.5-18.5`, and `300` Gaussian-noise synthetic EELGs (`278` passing blue cut -> **`2/300` (`0.67%`) FP at `Delta >= 8`** and **`0/300` at `Delta >= 16`**):

| `m_UV` (AB) | `M_UV` (`z = 16.5`) | Combined Illustrative `V_eff` (`Mpc^3`) | Combined `log10 Phi_95` | Blank-Fields `V_eff` (`Mpc^3`) | Blank-Fields `log10 Phi_95` | `MS 0451` Unmagnified `log10 Phi_95` |
|---:|---:|---:|---:|---:|---:|---:|
| `27.0` | `-21.2` | `951,480` | `-5.502` | `924,388` | `-5.489` | `-3.956` |
| `27.5` | `-20.7` | `806,010` | `-5.430` | `782,293` | `-5.417` | `-3.899` |
| `28.0` | `-20.2` | `406,617` | `-5.133` | `387,017` | `-5.111` | `-3.816` |
| `28.5` | `-19.7` | `79,443` | `-4.424` | `71,439` | `-4.377` | `-3.427` |

**Mandatory Methodological Caveat (Why These Are Illustrative List-Level Bounds):** Flux-level simulations omit image-plane source detection, morphology, multiband noise covariance, PSF aperture loss (shown explicitly as a dotted sensitivity curve on `MINERVA` in Fig 4A), and real catalog pre-selection cuts. Furthermore, for the `z = 0.55` cluster `MS 0451-0305`, an unmagnified image-plane calculation does NOT constitute a guaranteed lower bound without integrating source-plane area `dOmega/|mu|`, intrinsic brightening `2.5 log10|mu|`, and multiple-image deduplication. Full image-plane source injection and lensing deflection maps are required to upgrade these illustrative bounds to a calibrated luminosity function (`A · E2`).

---

## 7. Falsifiable Follow-Up Predictions (2027)

1. **JWST NIRSpec PRISM on `COSMOS_84213`, `COSMOS_107923`, `COSMOS_118438`:** Predicts low-z emission lines near `2.50 um` (`84213`) and `3.00 um` (`107923`, `118438`), resolving line identity and spatial morphology on `107923` (`0.119" NE` peak).
2. **JWST Cycle 5 `PID 10202 MIRAGE` Additional Epochs (2027):** Tests whether `MIDIS-z17-1`'s `o005/o009` `F444W` split (`+2.34` vs `-0.62 nJy`) converges toward the published `1.21 nJy` flux.
3. **`UDS-81105` (`Almal+ 1174089`):** NIRSpec PRISM will cleanly resolve the `z_phot = 0.537` vs `z ~ 3.8` vs `z ~ 14-15` model ambiguity.
