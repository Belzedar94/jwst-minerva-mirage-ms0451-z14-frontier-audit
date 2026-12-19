# Capa 6 Forensic Pre-Release Audit Checklist (`PLAYBOOK_PRE_RELEASE_FORENSICS.md` v3.0, v2 R2 Closure)

**Target Bundle:** `results/wave8_moonshots_superlatives/25_omega_jwst_roman_redshift_frontier_z14/bundle_p2_v2/`  
**Audit Date:** 2026-12-19 UTC  
**Overall Classification:** `B · E1 · [NULL]` (`DQ=4194308` Hazard: `A · E2 · [INFRA]`; `COSMOS_84213`: `B · E2 · [NULL]`; `MIRAGE MIDIS`: `B · E2 · [NULL]`; `UDS-81105`: `B · E1 · [OBJ]`)  
**Box 16 Status:** **`EXTERNAL_PENDING`** *(awaiting independent `GPT-6.3 Astra (max)` R2 sign-off!)*

---

## 16-Box Pre-Seal Verification Matrix

| Box | Checklist Item | Status | Evidence & Exact Verification Receipt (`bundle_p2_v2/`) |
|---:|---|---|---|
| **1** | Live **Gate V0+++** (`arXiv`, `Zenodo`, `SkyDex main + PRs`, `NED` with positive controls; complete credits) | **PASS** | `inputs/gate_v0_receipt.json` updated with all 5 prior SkyDex submissions (incl. `Wilson Ching Wai Fung @wilsoncwfung Roman 1023`), `Singh 2026 (zenodo.19394042)`, `Almal+ (2611.35791)`, `Gandolfi+ (2509.01664)`, `Liu+ (2608.07461)`, `Donnan+ (2610.12322)`, `Schouws+ (14.1793)`, `Arrabal Haro+ (2023)`, and `Castellano+2025` lower-z note. |
| **2** | Format-agnostic parsers + `dtype=str` IDs + **strict RFC 8259 JSON** (zero naked `NaN`/`Infinity`) | **PASS** | `T17` parses EVERY `.json` in both `inputs/` and `outputs/` with `parse_constant=_reject`; all `json.dumps` enforce `allow_nan=False`. |
| **3** | Multi-program archival cross-checks & matched real-pixel controls | **PASS** | 4 real-pixel controls (`JADES-GS-z14-0`, `MoM-z14`, `CEERS-93316`, `Capotauro` extended to `z = 36`) + 4 JWST programs (`PRIMER`, `MINERVA`, `MS 0451 PID 5058 + VENUS`, `MIRAGE PID 10202`). |
| **4** | Stage-2 exposure-level instrumental forensics (`_cal.fits` full-precision SCI+DQ + SIP-WCS blank-aperture MAD) | **PASS** | `inputs/ms0451_unreliable_bias_forensics.npz` (full-precision `float32` `0.885356 / 0.624061`, `DQ = 4194308 = UNRELIABLE_BIAS + JUMP_DET`, `WARM = 0`, `DO_NOT_USE = 0`) + `65` full-precision Stage-2 `_cal.fits` SCI+DQ cutouts (`stage2_cal_dithers_sci_dq.npz`) with blank-aperture MAD errors and central `DO_NOT_USE` masking. |
| **5** | Competing physical models, correlated blank-sky noise, un-rotated per-mosaic measurement, dynamic verdicts & negative-perturbation tests | **PASS** | Per-mosaic un-rotated `9x9` fractional photometry (`0.40-0.75"` sky) + `EE`-corrected alternate `Delta`; `3`-family SED fitter (`z_hi <= 36`, `z_lo = 1-8` cross-check); ALL `74` PRIMER + `99` MS + `231` MIRAGE rows dynamically re-fit; `T19` (zero `F300M` pixels -> flips verdict) & `T20` (inject LBG row -> flips survivor count `0 -> 1`) PASS. |
| **6** | Exact domain physics verified by non-circular unit tests | **PASS** | `T1` (IGM), `T2` (exact Lorentzian DLA), `T3` (analytic Einstein-de Sitter volume `< 5e-4`), `T4` (`9x9` fractional Gaussian PSF vs hot-pixel `p3_conc`). |
| **7** | Multi-wavelength SED / dust / brown-dwarf & archival counterpart checks | **PASS** | Calzetti (2000) dust, 5 low-z archetypes, M/L/T/Y brown dwarfs, JDox `EE` corrections, NED 5" cones, `Almal+ #1174089` refit. |
| **8** | Population & literature context check | **PASS** | Exact `Castellano+2025 Case 1 (-20.5, -5.60 +0.34/-0.44)` & `Perez-Gonzalez+2025 Table 3 (-18.29, -4.26 +0.28/-0.63)` plotted in Fig 4B; 32-candidate list frozen. |
| **9** | Multi-epoch persistence & negative-image controls | **PASS** | `MS 0451` (`30/30` fixed-PA artifact recurrence vs `>=3` epoch cut); `MIRAGE` (`POS = 11,343` vs `NEG = 3`); `MIDIS-z17-1` `o005/o009` epoch split transparently disclosed. |
| **10** | Explicit blind spots, measured overlap areas & illustrative UVLF qualifications | **PASS** | Measured weight-map areas (`296.27`, `9.185`, `1.588 arcmin^2`); PSF EE loss curve in Fig 4A; `2/300` (`dC2>=8`) / `0/300` (`>=16`) EELG FP; UVLF explicitly labeled **illustrative list-level bounds** (noting unmagnified cluster is NOT a guaranteed lower bound without `dOmega/|mu|`). |
| **11** | **4-Way Byte-Exact Offline Replay** (`LIVE == coldA_bare == coldB_runtests == populated_in_place`), bare Python 3.12, `-B -W error::RuntimeWarning`, `rc = 0`, `0 B` stderr, `0` network imports, `0 __pycache__`, R1 `bundle_p2/` untouched | **PASS** | Verified in fresh temp copy across all 4 modes (`100%` SHA-256 byte-exact parity, `20/20` tests PASS, `SHA256SUMS.txt == manifest.sha256`, `sys.dont_write_bytecode = True`); R1 `bundle_p2/` verified `39/39` byte-untouched. |
| **12** | Native visual QA of ALL 4 300-DPI PNGs + strict Agg geometry audit (`0` clipped lines/errorbars, `0` text/legend/data overlaps, `0` out-of-canvas, `0` `U+2013`/`U+2014` dashes) | **PASS** | All 4 PNGs natively inspected via `read_file` AND verified `4/4 PASS` in `outputs/figure_geometry_audit.json`; `T16` enforces zero `U+2013`/`U+2014` dashes across all `.py/.md/.txt/.json/.csv`. |
| **13** | Honest `DISCOVERY_CLASSIFICATION_SCALE.md` v1.0 calibration | **PASS** | 100% aligned to Astra R1 tiers (`DQ=4194308: A · E2 · [INFRA]`, `COSMOS_84213: B · E2 · [NULL]`, `MIRAGE MIDIS: B · E2 · [NULL]`, `3 MINERVA / UVLF / Overall: B · E1 · [NULL]`, `UDS-81105: B · E1 · [OBJ]`). |
| **14** | Concrete falsifiable follow-up predictions (2027) | **PASS** | Section 7 of `REPORT.md` specifies NIRSpec PRISM predictions for `COSMOS_84213/107923/118438` and `UDS-81105`, plus `2027 MIRAGE` epoch stacking on `MIDIS-z17-1`. |
| **15** | Ground-based AAVSO comparison stars `C1-C4` | **N/A** | `m = 27-31 AB` JWST NIRCam extragalactic targets; space-based JWST follow-up identifiers documented. |
| **16** | Independent **`GPT-6.3 Astra (max)`** R2 referee sign-off | **EXTERNAL_PENDING** | Sealed in `bundle_p2_v2/` and ready for `READY_FOR_ASTRA_MAX_GATE_R2`. |
