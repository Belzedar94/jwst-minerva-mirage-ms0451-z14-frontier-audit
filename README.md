# Wave 8 Front 25 (v2): JWST z > 14.44 Redshift Frontier Multi-Survey Audit, Stage-2 Detector Forensics & Illustrative List-Level Bounds

**SkyDex Hunt:** `/hunt: redshift-frontier-z14` (Rohan Naidu)  
**Revision:** `bundle_p2_v2/` (complete R2 closure addressing every item of `ASTRA_AUDIT_JWST_REDSHIFT_FRONTIER_Z14_R1.md`; R1 `bundle_p2/` preserved 100% byte-untouched!)  
**Honest `DISCOVERY_CLASSIFICATION_SCALE.md` v1.0 Tiers (Aligned to Astra R1):**
- **Overall:** **`B · E1 · [NULL]`**
- **`DQ = 4194308` (`UNRELIABLE_BIAS + JUMP_DET`) Fixed-PA Pipeline Hazard:** **`A · E2 · [INFRA]`**
- **`COSMOS_84213` Low-z Medium-Band Preference:** **`B · E2 · [NULL]`**
- **Dec-2026 `PID 10202 MIRAGE` Multi-Epoch Audit of `MIDIS-z17/z25`:** **`B · E2 · [NULL]`**
- **Three `PID 7814 MINERVA` Refutations (`COSMOS_84213` `B · E2`, `COSMOS_107923` `B · E1`, `COSMOS_118438` `B · E1`):** **`B · E1 · [NULL]`**
- **Three-Frontier List-Level Null & Illustrative UVLF Bounds:** **`B · E1 · [NULL]`**
- **`UDS-81105` Model-Dependent Follow-Up Candidate:** **`B · E1 · [OBJ]`**

---

## Executive Summary (v2 R2 Closure Highlights)

1. **JWST 3.0 Stage-2 Detector Pipeline Hazard (`A · E2 · [INFRA]`):** Two bright (`m_LW = 26.7 AB`), 5-visit `PID 5058` LW dropouts in `MS 0451-0305` (`MS0451_LW_1335`: fake `z = 19.4, dChi2 = +25.3`; `MS0451_LW_1352`: fake `z = 16.9, dChi2 = +17.6`) recur in `30/30` detector measurements on `NRCBLONG` dither 3 (`(31, 1554)` and `(79, 715)`, fixed `PA_V3 = 68.91 deg`, outside `VENUS o022`). Full-precision `float32` Stage-2 SCI+DQ stamps from `jw05058001001_03101_00003_nrcblong_cal.fits` (`0.885356` and `0.624061 MJy/sr`; native `p3 = 0.9001` and `0.8599`) prove official JWST 3.0 bitmask **`DQ = 4194308 = UNRELIABLE_BIAS (4194304 = 2^22) + JUMP_DET (4 = 2^2)`** with **`WARM (4096) = 0`** and **`DO_NOT_USE (1) = 0`**. (R1's thermal/"warm pixel" label and blanket bit-22 veto are withdrawn pending clean-source loss tests.)
2. **Un-Rotated Per-Mosaic `PID 7814 MINERVA` 8-Medium-Band + Stage-2 `_cal.fits` Audit (`COSMOS_84213: B · E2`, `COSMOS_107923 / 118438: B · E1`):** Replacing R1's rotated array-index stacks with exact per-mosaic WCS `9x9` fractional circular apertures (`r = 0.14"`, `0.40-0.75"` sky annulus), blank-aperture MAD errors on BOTH mosaics AND frozen Stage-2 `_cal.fits` SCI+DQ cutouts, and JDox point-source encircled-energy (`EE`) checks yields:
   - `COSMOS_35731` (blind validator, CAPERS `z_spec = 3.6535`): `F300M = +9.40s`, `z_lo = 3.5`, `Delta = -9.91` (`EE: -8.65`), `19/19` total (`7/7` clean no-DNU dithers).
   - `COSMOS_84213` (`B · E2`, 0 NIRSpec; `Castellano+2025` already favored lower-z): `F250M = +5.26s`, `Delta = -14.98` (`EE: -13.93`, LOO w/o `F250M` = `-4.22`), `11/12` total (`8/9` clean dithers, `p3_med = 0.338`).
   - `COSMOS_107923` (`B · E1`, `0.486"` NE CAPERS slit `z = 5.235`): `F300M = +10.88s` (`0.119"` NE in-aperture peak; exact alignment / `[O III]` / merger claims withdrawn), `Delta = -9.35` (`EE: -6.75`, LOO w/o `F300M` = `-0.34`), `6/6` total (`3/3` clean dithers).
   - `COSMOS_118438` (`B · E1`, 0 NIRSpec; `Castellano+2025` already favored lower-z): `F300M = +3.23s`, `z = 10.0` `chi2 = 11.658` vs `z = 14.5` `chi2 = 15.619`, `Delta = -7.00` (`EE: -6.57`), `3/3` total positive (`1/1` clean no-DNU dither `21.72 +/- 8.21 nJy`).
3. **Dec-2026 `PID 10202 MIRAGE` Pixel-Level Audit of `MIDIS-z17/z25` (`B · E2 · [NULL]`):** All `30/30` per-visit cutouts recomputed directly from frozen pixels (`MIDIS-z17-1 F444W = +1.46 +/- 0.74 nJy`, `o005/o009` split `+2.34 +/- 0.89` vs `-0.62 +/- 1.36 nJy`; `o006 F356W` saturated peak at exact **`0.326" SE`**, confirmed in `jw10202006001_06101_00001_nrcblong_cal.fits`; `MIDIS-z17-2/3` and `MIDIS-z25-1` `0.39-1.64 sigma` consistent with Table 2 `F444W`; `29.22 AB` on `z17-3` is `F277W`).
4. **Dynamic Three-Frontier List-Level Null & Illustrative UVLF Bounds (`B · E1 · [NULL]`):** Re-fitting ALL `74/74` PRIMER pre-candidates (`58` in MINERVA, `55` 16-band), `99/99` `MS 0451` rows (`85` passing `wht >= 0.50`), and `231/231` `MIRAGE` rows (`11` 7-band) dynamically inside `reproduce_all.py` yields **zero new survivors** at `(Delta >= 8, P >= 0.85)` or `(Delta >= 16, P >= 0.95)`. `UDS-81105` (`B · E1 · [OBJ]`, `Almal+ 2611.35791` `#1174089` `z_phot = 0.537`) gives `Delta = -3.97` (`blue S/N = +2.61`) at exact `(34.433302, -5.090253)` vs `+8.54` at `(34.43330, -5.09022)`, with `2/3` clean `F182M` dithers `+10.74 +/- 10.91 nJy` (inconclusive; redshift cap withdrawn).
5. **100% Dynamic Offline Verification (`20/20` Tests incl. Pixel & Row Perturbations):** Bare Python 3.12 (`numpy + scipy + matplotlib + Pillow`, zero `astropy`, zero network, zero `filterwarnings`), `rc = 0`, `0 B` stderr under `-B -W error::RuntimeWarning`, `4/4` 300-DPI PNGs passing strict Agg geometry audit, 4-way byte-exact replay (`LIVE == coldA_bare == coldB_runtests == populated_in_place`).

---

## Offline Reproduction (~50 s, Zero Network)

```bash
python -B -W error::RuntimeWarning reproduce_all.py
python -B -W error::RuntimeWarning reproduce_all.py --run-tests
python -B -W error::RuntimeWarning reproduce_all.py --check-manifest
```
