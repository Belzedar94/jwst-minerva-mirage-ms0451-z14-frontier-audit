"""
Pure-NumPy three-family competing-model SED fitter (extended to z = 36.0!) and
flat Lambda-CDM comoving shell-volume engine for Wave 8 Front 25 (v2).
Zero astropy, zero network, zero warning suppression.
"""
import json
import math
from pathlib import Path
import numpy as np


def load_svo_filters(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        w = np.asarray(v["wave_um"], dtype=np.float64)
        t = np.asarray(v["trans"], dtype=np.float64)
        wt = t / np.maximum(w, 1e-6)
        norm = float(np.trapezoid(wt, w))
        lam_eff = float(np.trapezoid(w * wt, w) / max(norm, 1e-30))
        out[k.upper()] = {"w": w, "wt_norm": wt / max(norm, 1e-30), "lam_eff_um": lam_eff}
    return out


def inoue14_igm_transmission(lam_obs_um: np.ndarray, z: float) -> np.ndarray:
    """Approximation to Inoue et al. (2014, MNRAS 442, 1805) IGM Lyman-series + continuum + GP trough attenuation."""
    lam_rest_A = lam_obs_um * 1e4 / (1.0 + z)
    tau = np.zeros_like(lam_rest_A, dtype=np.float64)
    ly_lines = (
        (1215.67, 0.0036, 1.70e-3, 1.18e-5),
        (1025.72, 0.0017, 1.18e-3, 1.05e-5),
        (972.54,  0.0012, 8.95e-4, 9.75e-6),
        (949.74,  0.00093, 7.18e-4, 9.10e-6),
        (937.80,  0.00075, 5.95e-4, 8.50e-6),
    )
    for l0, a1, a2, a3 in ly_lines:
        m = lam_rest_A < l0
        if not np.any(m):
            continue
        zp1 = lam_obs_um[m] * 1e4 / l0
        t_i = np.where(zp1 < 2.2, a1 * (zp1 ** 1.2), np.where(zp1 < 5.7, a2 * (zp1 ** 3.7), a3 * (zp1 ** 5.5)))
        tau[m] += t_i
    mc = lam_rest_A < 911.8
    if np.any(mc):
        tau[mc] += 25.0
    if z > 6.0:
        mgp = lam_rest_A < 1215.67
        tau[mgp] += 5.0 * ((1.0 + z) / 7.0) ** 3.0
    return np.exp(-np.minimum(tau, 50.0))


def dla_damping_transmission(lam_obs_um: np.ndarray, z: float, log_nhi: float) -> np.ndarray:
    """Exact atomic-physics Lorentzian Lyman-alpha damping wing redward of 1215.67 A."""
    if log_nhi <= 18.0:
        return np.ones_like(lam_obs_um, dtype=np.float64)
    lam_rest_A = lam_obs_um * 1e4 / (1.0 + z)
    nhi = 10.0 ** log_nhi
    dl = np.maximum(lam_rest_A - 1215.67, 0.5)
    tau = np.where(lam_rest_A > 1215.67, 2.882e-26 * nhi * ((1215.67 / dl) ** 2), 50.0)
    return np.exp(-np.minimum(tau, 50.0))


def calzetti_k(lam_um: np.ndarray) -> np.ndarray:
    """Calzetti et al. (2000) dust attenuation law k(lambda) with R_V = 4.05."""
    x = 1.0 / np.clip(lam_um, 0.12, 2.20)
    k = np.where(
        lam_um < 0.63,
        2.659 * (-2.156 + 1.509 * x - 0.198 * x * x + 0.011 * x * x * x) + 4.05,
        2.659 * (-1.857 + 1.040 * x) + 4.05,
    )
    return np.maximum(0.0, np.where(lam_um > 2.20, 0.4 * (2.20 / lam_um) ** 1.6, k))


def comoving_volume_per_arcmin2(z1: float, z2: float, H0: float = 70.0, Om: float = 0.3, Ol: float = 0.7) -> float:
    """Exact flat Lambda-CDM comoving volume [Mpc^3 / arcmin^2] from z1 to z2."""
    dh = 299792.458 / H0
    zs = np.linspace(0.0, z2, 4000)
    ez = np.sqrt(Om * (1.0 + zs) ** 3 + Ol)
    dc = np.zeros_like(zs)
    dc[1:] = np.cumsum(0.5 * (1.0 / ez[:-1] + 1.0 / ez[1:]) * np.diff(zs)) * dh
    m = (zs >= z1) & (zs <= z2)
    dv_dz_sr = dh * (dc[m] ** 2) / ez[m]
    v_sr = float(np.trapezoid(dv_dz_sr, zs[m]))
    return v_sr * ((math.pi / (180.0 * 60.0)) ** 2)


def abs_uv_mag(m_uv_ab: float, z: float, H0: float = 70.0, Om: float = 0.3, Ol: float = 0.7) -> float:
    """Rest-frame M_UV = m_UV - DM(z) + 2.5 log10(1 + z) for flat Lambda-CDM."""
    dh = 299792.458 / H0
    zs = np.linspace(0.0, z, 2000)
    ez = np.sqrt(Om * (1.0 + zs) ** 3 + Ol)
    dc = float(np.trapezoid(1.0 / ez, zs)) * dh
    dl_pc = dc * (1.0 + z) * 1e6
    dm = 5.0 * math.log10(dl_pc / 10.0)
    return m_uv_ab - dm + 2.5 * math.log10(1.0 + z)


class CompetingSEDFitter:
    """
    Vectorized three-family competing-model SED fitter:
      1. High-z Lyman-break galaxies (z = 10.0..36.0): beta in [-2.8, -0.8], IGM + DLA damping wing.
         (Extended to z = 36.0 so ultra-red targets like Capotauro test Gandolfi+2025 z ~ 32 honestly!)
      2. Low-z dusty/quiescent Balmer-break + extreme EELGs (z = 0.2..9.5; also reports z = 1.0..8.0 restriction).
      3. Galactic ultra-cool M/L/T/Y brown dwarfs (T_eff = 350..2600 K with H2O/CH4/CO absorption bands).
    """

    def __init__(self, filter_names: list[str], filters_db: dict, z_hi_max: float = 36.0):
        self.fdb = filters_db
        self.fnames = [f.upper() for f in filter_names]
        self.z_hi_max = float(z_hi_max)
        self.w_um = np.geomspace(0.55, 18.0, 2600)
        self.W_flt = np.zeros((len(self.fnames), len(self.w_um)), dtype=np.float64)
        dw = np.zeros_like(self.w_um)
        dw[0] = 0.5 * (self.w_um[1] - self.w_um[0])
        dw[-1] = 0.5 * (self.w_um[-1] - self.w_um[-2])
        dw[1:-1] = 0.5 * (self.w_um[2:] - self.w_um[:-2])
        for i, fn in enumerate(self.fnames):
            wf = self.fdb[fn]["w"]
            wtf = self.fdb[fn]["wt_norm"]
            ti = np.interp(self.w_um, wf, wtf, left=0.0, right=0.0)
            ww = ti * dw
            self.W_flt[i] = ww / max(float(np.sum(ww)), 1e-30)
        self._build_templates()

    def _build_templates(self):
        w = self.w_um

        # Family 1: High-z LBG (z = 10.0..24.0 step 0.1, plus 24.2..z_hi_max step 0.2)
        z_grid_hi = list(np.round(np.arange(10.0, 24.05, 0.1), 2))
        if self.z_hi_max > 24.0:
            z_grid_hi.extend(list(np.round(np.arange(24.2, self.z_hi_max + 0.05, 0.2), 2)))

        hi_z, hi_meta, hi_syn = [], [], []
        for z in z_grid_hi:
            zf = float(z)
            igm = inoue14_igm_transmission(w, zf)
            for dla in (0.0, 21.5, 22.3):
                tr = igm * dla_damping_transmission(w, zf, dla)
                for beta in (-2.8, -2.4, -2.0, -1.6, -1.2, -0.8):
                    fnu = ((w / 3.0) ** (beta + 2.0)) * tr
                    syn = self.W_flt @ fnu
                    mx = float(np.max(syn))
                    if mx > 0.0:
                        hi_syn.append(syn / mx)
                        hi_z.append(zf)
                        hi_meta.append({"z": zf, "beta": float(beta), "log_nhi": float(dla)})
        self.hi_syn = np.asarray(hi_syn, dtype=np.float64)
        self.hi_z = np.asarray(hi_z, dtype=np.float64)
        self.hi_meta = hi_meta

        # Family 2: Low-z dusty / quiescent / extreme EELG (z = 0.2..9.5)
        lo_z, lo_meta, lo_syn = [], [], []
        avs = (0.0, 0.8, 1.8, 3.0, 4.5, 6.0)
        for z in np.round(np.arange(0.2, 9.55, 0.1), 2):
            zf = float(z)
            w_rest = w / (1.0 + zf)
            igm = inoue14_igm_transmission(w, zf)
            k_cal = calzetti_k(w_rest)
            balmer_step = 1.0 / (1.0 + np.exp(-np.clip((w_rest - 0.375) / 0.012, -50.0, 50.0)))
            d4000_step = 1.0 / (1.0 + np.exp(-np.clip((w_rest - 0.400) / 0.015, -50.0, 50.0)))
            c_sb = ((w_rest / 0.5) ** 0.3) * (0.25 + 0.75 * balmer_step)
            c_psb = ((w_rest / 0.5) ** 0.5) * (0.06 + 0.94 * balmer_step) * np.exp(-np.maximum(0.0, w_rest - 1.6) / 3.0)
            c_old = ((w_rest / 0.5) ** 1.2) * (0.02 + 0.98 * d4000_step) * np.exp(-np.maximum(0.0, w_rest - 1.6) / 2.2)

            def lp(l0_um: float, ew_A: float) -> np.ndarray:
                sig = 0.0025 * l0_um
                return (ew_A * 1e-4 / (math.sqrt(2.0 * math.pi) * sig)) * np.exp(-0.5 * ((w_rest - l0_um) / sig) ** 2)

            lines_mod = (
                lp(0.3727, 150.0) + lp(0.4861, 100.0) + lp(0.4959, 100.0)
                + lp(0.5007, 300.0) + lp(0.6563, 350.0) + lp(1.282, 40.0) + lp(1.875, 80.0)
            )
            lines_ext = (
                lp(0.3727, 300.0) + lp(0.4861, 450.0) + lp(0.4959, 620.0)
                + lp(0.5007, 1880.0) + lp(0.6563, 2000.0) + lp(0.9531, 250.0)
                + lp(1.282, 180.0) + lp(1.875, 350.0)
            )
            lines_ultra = 1.8 * lines_ext

            archetypes = (
                ("SB_modEL", c_sb * (1.0 + lines_mod)),
                ("EELG_ext", c_sb * (1.0 + lines_ext)),
                ("EELG_ult", c_sb * (1.0 + lines_ultra)),
                ("PSB_Balm", c_psb * (1.0 + 0.1 * lines_mod)),
                ("Quies_4k", c_old),
            )
            for aname, base in archetypes:
                for av in avs:
                    if aname == "Quies_4k" and av > 3.5:
                        continue
                    atten = 10.0 ** (-0.4 * av * k_cal / 4.05)
                    fnu = base * atten * igm
                    syn = self.W_flt @ fnu
                    mx = float(np.max(syn))
                    if mx > 0.0:
                        lo_syn.append(syn / mx)
                        lo_z.append(zf)
                        lo_meta.append({"z": zf, "type": aname, "Av": float(av)})
        self.lo_syn = np.asarray(lo_syn, dtype=np.float64)
        self.lo_z = np.asarray(lo_z, dtype=np.float64)
        self.lo_meta = lo_meta

        # Family 3: Galactic ultra-cool M/L/T/Y brown dwarfs
        bd_meta, bd_syn = [], []
        h_k = 14387.77
        for teff in (350, 450, 550, 700, 850, 1000, 1200, 1400, 1650, 1900, 2200, 2600):
            x = np.clip(h_k / (w * teff), 1e-4, 200.0)
            bnu = (w ** -3.0) / np.expm1(x)
            t_cool = max(0.0, min(1.0, (1600.0 - teff) / 1100.0))
            h2o_d = max(0.0, min(1.0, (2600.0 - teff) / 1400.0))
            for ch4_scale in (0.4, 1.0, 1.8):
                tau_mol = (
                    h2o_d * 2.2 * np.exp(-0.5 * ((w - 1.40) / 0.08) ** 2)
                    + h2o_d * 2.6 * np.exp(-0.5 * ((w - 1.88) / 0.11) ** 2)
                    + h2o_d * 3.0 * np.exp(-0.5 * ((w - 2.70) / 0.20) ** 2)
                    + t_cool * ch4_scale * 2.5 * np.exp(-0.5 * ((w - 1.68) / 0.09) ** 2)
                    + t_cool * ch4_scale * 3.0 * np.exp(-0.5 * ((w - 2.30) / 0.12) ** 2)
                    + t_cool * ch4_scale * 4.5 * np.exp(-0.5 * ((w - 3.35) / 0.22) ** 2)
                    + 1.2 * np.exp(-0.5 * ((w - 4.65) / 0.14) ** 2)
                )
                fnu = bnu * np.exp(-tau_mol)
                syn = self.W_flt @ fnu
                mx = float(np.max(syn))
                if mx > 0.0:
                    bd_syn.append(syn / mx)
                    bd_meta.append({"Teff_K": int(teff), "ch4_scale": float(ch4_scale)})
        self.bd_syn = np.asarray(bd_syn, dtype=np.float64)
        self.bd_meta = bd_meta

    @staticmethod
    def _best_fit_family(syn_mat: np.ndarray, f_obs: np.ndarray, e_obs: np.ndarray, mask: np.ndarray):
        S = syn_mat[:, mask]
        f = f_obs[mask]
        inv_v = 1.0 / (e_obs[mask] ** 2)
        num = S @ (f * inv_v)
        den = np.maximum((S * S) @ inv_v, 1e-30)
        amp = np.maximum(0.0, num / den)
        res = f[None, :] - amp[:, None] * S
        chi2 = np.sum((res * res) * inv_v[None, :], axis=1)
        idx = int(np.argmin(chi2))
        return idx, float(chi2[idx]), float(amp[idx]), chi2, amp

    def fit(self, fluxes_njy: dict, errs_njy: dict, sys_floor: float = 0.05, z_hi_cap: float = 24.0) -> dict:
        """
        Fit competing models. Note: z_hi_cap defaults to 24.0 for standard z=14.5-24 frontier
        searches, and can be set to 36.0 (e.g. Capotauro) to test ultra-high-z z~32 solutions!
        """
        f_obs = np.array([float(fluxes_njy.get(fn, np.nan)) if fluxes_njy.get(fn) is not None else np.nan for fn in self.fnames], dtype=np.float64)
        e_raw = np.array([float(errs_njy.get(fn, np.nan)) if errs_njy.get(fn) is not None else np.nan for fn in self.fnames], dtype=np.float64)
        mask = np.isfinite(f_obs) & np.isfinite(e_raw) & (e_raw > 0.0)
        e_eff = np.sqrt(e_raw ** 2 + (sys_floor * np.maximum(np.where(mask, f_obs, 0.0), 0.0)) ** 2)

        m_cap = self.hi_z <= z_hi_cap + 1e-6
        hi_syn_c = self.hi_syn[m_cap]
        hi_z_c = self.hi_z[m_cap]
        hi_meta_c = [self.hi_meta[k] for k in np.where(m_cap)[0]]

        i_hi, c_hi, a_hi, chi2_hi_all, amp_hi_all = self._best_fit_family(hi_syn_c, f_obs, e_eff, mask)
        m_145 = hi_z_c >= 14.5
        i_145_rel = int(np.argmin(chi2_hi_all[m_145]))
        idx_145 = int(np.where(m_145)[0][i_145_rel])
        c_hi_145 = float(chi2_hi_all[idx_145])
        a_hi_145 = float(amp_hi_all[idx_145])

        i_lo, c_lo, a_lo, chi2_lo_all, _ = self._best_fit_family(self.lo_syn, f_obs, e_eff, mask)
        m_lo18 = (self.lo_z >= 1.0) & (self.lo_z <= 8.0)
        idx_lo18 = int(np.where(m_lo18)[0][int(np.argmin(chi2_lo_all[m_lo18]))])
        c_lo18 = float(chi2_lo_all[idx_lo18])

        i_bd, c_bd, a_bd, _, _ = self._best_fit_family(self.bd_syn, f_obs, e_eff, mask)

        # Profile-likelihood galaxy redshift weight P(z > 14.5) (excludes brown dwarfs, grid-dependent!)
        z_prof, c_prof = [], []
        for zv in np.unique(self.lo_z):
            z_prof.append(float(zv))
            c_prof.append(float(np.min(chi2_lo_all[self.lo_z == zv])))
        for zv in np.unique(hi_z_c):
            z_prof.append(float(zv))
            c_prof.append(float(np.min(chi2_hi_all[hi_z_c == zv])))
        z_prof = np.asarray(z_prof)
        c_prof = np.asarray(c_prof)
        l_prof = np.exp(-0.5 * (c_prof - float(np.min(c_prof))))
        p_z_gt_14p5 = float(np.sum(l_prof[z_prof >= 14.5]) / max(float(np.sum(l_prof)), 1e-30))

        return {
            "n_bands": int(np.sum(mask)),
            "z_hi_cap": float(z_hi_cap),
            "best_hi": {**hi_meta_c[i_hi], "chi2": round(c_hi, 3), "amp": round(a_hi, 4)},
            "best_hi_zge14p5": {**hi_meta_c[idx_145], "chi2": round(c_hi_145, 3), "amp": round(a_hi_145, 4)},
            "best_lo": {**self.lo_meta[i_lo], "chi2": round(c_lo, 3), "amp": round(a_lo, 4)},
            "best_lo_z1_8": {**self.lo_meta[idx_lo18], "chi2": round(c_lo18, 3)},
            "best_bd": {**self.bd_meta[i_bd], "chi2": round(c_bd, 3), "amp": round(a_bd, 4)},
            "delta_chi2_lo_minus_hi": round(c_lo - c_hi, 3),
            "delta_chi2_lo_minus_z14p5": round(c_lo - c_hi_145, 3),
            "delta_chi2_lo18_minus_z14p5": round(c_lo18 - c_hi_145, 3),
            "delta_chi2_bd_minus_hi": round(c_bd - c_hi, 3),
            "p_z_gt_14p5": round(p_z_gt_14p5, 5),
            "best_hi_model_nJy": {self.fnames[j]: round(float(a_hi * hi_syn_c[i_hi, j]), 4) for j in range(len(self.fnames))},
            "best_hi_zge14p5_model_nJy": {self.fnames[j]: round(float(a_hi_145 * hi_syn_c[idx_145, j]), 4) for j in range(len(self.fnames))},
            "best_lo_model_nJy": {self.fnames[j]: round(float(a_lo * self.lo_syn[i_lo, j]), 4) for j in range(len(self.fnames))},
            "best_bd_model_nJy": {self.fnames[j]: round(float(a_bd * self.bd_syn[i_bd, j]), 4) for j in range(len(self.fnames))},
        }
