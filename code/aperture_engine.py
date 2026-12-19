"""
Exact 9x9 oversampled fractional circular aperture photometry, 0.40-0.75"
sigma-clipped sky annulus, empirical blank-aperture MAD correlated-noise
estimator (for both mosaics and Stage-2 _cal.fits), JWST DQ masking, and
WCS North-up reprojection. Pure numpy + scipy, zero astropy.
"""
import math
import numpy as np
from scipy import ndimage


def fractional_circle_weights(ny: int, nx: int, cx: float, cy: float, r_px: float, oversample: int = 9) -> np.ndarray:
    """Compute exact oversampled fractional overlap of each pixel with circle radius r_px around (cx, cy)."""
    w = np.zeros((ny, nx), dtype=np.float64)
    x0 = max(0, int(math.floor(cx - r_px - 1.0)))
    x1 = min(nx, int(math.ceil(cx + r_px + 2.0)))
    y0 = max(0, int(math.floor(cy - r_px - 1.0)))
    y1 = min(ny, int(math.ceil(cy + r_px + 2.0)))
    if x1 <= x0 or y1 <= y0:
        return w
    yy, xx = np.mgrid[y0:y1, x0:x1]
    offs = np.linspace(-0.5 + 0.5 / oversample, 0.5 - 0.5 / oversample, oversample)
    acc = np.zeros_like(xx, dtype=np.float64)
    r2 = r_px * r_px
    for dy in offs:
        dy2 = (yy + dy - cy) ** 2
        for dx in offs:
            acc += ((xx + dx - cx) ** 2 + dy2 <= r2).astype(np.float64)
    w[y0:y1, x0:x1] = acc / float(oversample * oversample)
    return w


def measure_cutout_fractional(
    img_njy: np.ndarray,
    cx: float,
    cy: float,
    pix_arcsec: float,
    diam_arcsec: float = 0.28,
    r_in_arcsec: float = 0.40,
    r_out_arcsec: float = 0.75,
    oversample: int = 9,
    dq: np.ndarray | None = None,
    ee_corr: float = 1.0,
    cd_matrix: np.ndarray | None = None,
) -> dict:
    """
    Measure flux and blank-aperture empirical MAD error on a real-pixel cutout
    (mosaic or Stage-2 _cal.fits) using 9x9 fractional pixels and a 0.40-0.75"
    sigma-clipped local sky annulus.
    """
    arr = np.asarray(img_njy, dtype=np.float64)
    ny, nx = arr.shape
    r_ap = (diam_arcsec / 2.0) / pix_arcsec
    r_in = r_in_arcsec / pix_arcsec
    r_out = r_out_arcsec / pix_arcsec

    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(xx - cx, yy - cy)

    valid = np.isfinite(arr) & (arr != 0.0)
    if dq is not None:
        dq_u = np.asarray(dq, dtype=np.uint32)
        dnu = (dq_u & np.uint32(1)) != 0
        valid = valid & (~dnu)
    else:
        dnu = np.zeros((ny, nx), dtype=bool)

    w_ap = fractional_circle_weights(ny, nx, cx, cy, r_ap, oversample=oversample)
    ap_touch = w_ap > 0.0
    has_central_dnu = bool(np.any(dnu & ap_touch))
    w_tot = float(np.sum(w_ap))
    w_good = float(np.sum(w_ap[valid]))
    ap_cov = w_good / max(w_tot, 1e-12)

    sky_m = (rr >= r_in) & (rr <= r_out) & valid
    if int(np.sum(sky_m)) < 16:
        sky_m = (rr >= r_in) & valid
    if ap_cov < 0.50 or int(np.sum(sky_m)) < 12:
        return {
            "flux_nJy": float("nan"), "err_nJy": float("nan"), "snr": float("nan"),
            "flux_ee_nJy": float("nan"), "err_ee_nJy": float("nan"),
            "p3_conc": float("nan"), "n_blank_ap": 0, "has_central_dnu": has_central_dnu,
            "ap_cov": round(ap_cov, 4), "bkg_nJy_per_pix": float("nan"),
        }

    sv = arr[sky_m]
    med = float(np.median(sv))
    mad_pix = float(1.4826 * np.median(np.abs(sv - med)))
    clean_s = sv[np.abs(sv - med) < 2.5 * max(mad_pix, 1e-9)]
    bkg = float(np.median(clean_s)) if len(clean_s) >= 10 else med

    # Fractional-pixel aperture flux (rescaled cleanly if partial valid coverage)
    flux_raw = float(np.sum((arr[valid] - bkg) * w_ap[valid])) * (w_tot / max(w_good, 1e-12))

    # Empirical correlated-noise blank-aperture MAD using identical 9x9 fractional kernel!
    rad_i = int(math.ceil(r_ap + 1.0))
    kern = fractional_circle_weights(2 * rad_i + 1, 2 * rad_i + 1, float(rad_i), float(rad_i), r_ap, oversample=oversample)
    k_touch = kern > 0.0
    bright = (~valid) | (np.abs(arr - bkg) > 3.5 * max(mad_pix, 1e-9))
    step = max(2, int(round(2.0 * r_ap + 1.0)))
    min_dist = max(0.50 / pix_arcsec, 2.2 * r_ap)
    blank_aps = []
    for yk in range(rad_i + 1, ny - rad_i - 1, step):
        for xk in range(rad_i + 1, nx - rad_i - 1, step):
            if math.hypot(xk - cx, yk - cy) < min_dist:
                continue
            sub = arr[yk - rad_i:yk + rad_i + 1, xk - rad_i:xk + rad_i + 1]
            sub_b = bright[yk - rad_i:yk + rad_i + 1, xk - rad_i:xk + rad_i + 1]
            if np.any(sub_b[k_touch]):
                continue
            blank_aps.append(float(np.sum((sub[k_touch] - bkg) * kern[k_touch])))

    # If small cutout yields < 12 non-overlapping blank apertures, use finer 1-step grid excluding bright pixels
    if len(blank_aps) < 12:
        step2 = max(1, step // 2)
        blank_aps = []
        for yk in range(rad_i + 1, ny - rad_i - 1, step2):
            for xk in range(rad_i + 1, nx - rad_i - 1, step2):
                if math.hypot(xk - cx, yk - cy) < min_dist:
                    continue
                sub = arr[yk - rad_i:yk + rad_i + 1, xk - rad_i:xk + rad_i + 1]
                sub_b = bright[yk - rad_i:yk + rad_i + 1, xk - rad_i:xk + rad_i + 1]
                if np.any(sub_b[k_touch]):
                    continue
                blank_aps.append(float(np.sum((sub[k_touch] - bkg) * kern[k_touch])))

    if len(blank_aps) >= 8:
        sa = np.asarray(blank_aps, dtype=np.float64)
        err_raw = max(float(1.4826 * np.median(np.abs(sa - np.median(sa)))), 1e-4)
    else:
        err_raw = max(1.5 * mad_pix * math.sqrt(w_tot), 1e-4)

    # 3x3 single-pixel concentration (max positive pixel / sum of positive 3x3 pixels)
    ix, iy = int(round(cx)), int(round(cy))
    if 1 <= ix < nx - 1 and 1 <= iy < ny - 1:
        sub3 = np.where(valid[iy - 1:iy + 2, ix - 1:ix + 2], arr[iy - 1:iy + 2, ix - 1:ix + 2] - bkg, 0.0)
        p3_pos = np.maximum(sub3, 0.0)
        p3_conc = float(np.max(p3_pos) / max(float(np.sum(p3_pos)), 1e-9))
    else:
        p3_conc = float("nan")

    out = {
        "flux_nJy": round(flux_raw, 4),
        "err_nJy": round(err_raw, 4),
        "snr": round(flux_raw / err_raw, 3),
        "flux_ee_nJy": round(flux_raw / ee_corr, 4),
        "err_ee_nJy": round(err_raw / ee_corr, 4),
        "p3_conc": round(p3_conc, 4) if math.isfinite(p3_conc) else None,
        "n_blank_ap": len(blank_aps),
        "has_central_dnu": has_central_dnu,
        "ap_cov": round(ap_cov, 4),
        "bkg_nJy_per_pix": round(bkg, 5),
    }

    if cd_matrix is not None:
        in_ap = (rr <= max(r_ap, 1.5)) & valid
        if np.any(in_ap):
            masked = np.where(in_ap, arr - bkg, -1e30)
            pj, pi = np.unravel_index(int(np.argmax(masked)), masked.shape)
            d_e = (cd_matrix[0, 0] * (pi - cx) + cd_matrix[0, 1] * (pj - cy)) * 3600.0
            d_n = (cd_matrix[1, 0] * (pi - cx) + cd_matrix[1, 1] * (pj - cy)) * 3600.0
            out["peak_in_ap_dE_arcsec"] = round(float(d_e), 4)
            out["peak_in_ap_dN_arcsec"] = round(float(d_n), 4)
            out["peak_in_ap_dist_arcsec"] = round(float(math.hypot(d_e, d_n)), 4)
    return out


def reproject_to_north_up(img: np.ndarray, cx: float, cy: float, cd_matrix: np.ndarray, out_half: int = 24, out_pix: float = 0.0629) -> np.ndarray:
    """
    Exact affine reprojection of a mosaic cutout onto a North-up (+y = N),
    East-left (-x = E) grid centered on (cx, cy) at pixel scale out_pix.
    Eliminates rotated array-index addition bugs when visualizing multi-PA mosaics!
    """
    n_out = 2 * out_half + 1
    oy, ox = np.mgrid[0:n_out, 0:n_out]
    # Output tangent-plane offsets in degrees: East is -x (astronomical North-up, East-left), North is +y
    d_ra_deg = -(ox - out_half) * (out_pix / 3600.0)
    d_dec_deg = (oy - out_half) * (out_pix / 3600.0)
    inv_cd = np.linalg.inv(cd_matrix)
    in_x = cx + inv_cd[0, 0] * d_ra_deg + inv_cd[0, 1] * d_dec_deg
    in_y = cy + inv_cd[1, 0] * d_ra_deg + inv_cd[1, 1] * d_dec_deg
    src = np.nan_to_num(np.asarray(img, dtype=np.float64), nan=0.0)
    return ndimage.map_coordinates(src, [in_y, in_x], order=1, mode="constant", cval=0.0)


def inv_var_combine(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """Exact inverse-variance weighted combination of (flux, err) measurements."""
    good = [(float(f), float(e)) for f, e in pairs if math.isfinite(f) and math.isfinite(e) and e > 0.0]
    if not good:
        return float("nan"), float("nan")
    ws = np.array([1.0 / (e * e) for _, e in good], dtype=np.float64)
    fs = np.array([f for f, _ in good], dtype=np.float64)
    fc = float(np.sum(ws * fs) / np.sum(ws))
    ec = float(1.0 / math.sqrt(float(np.sum(ws))))
    return fc, ec


def inv_var_stack_snr(fluxes: dict, errs: dict, bands: list[str]) -> float:
    """Inverse-variance stacked S/N across a subset of bands."""
    num, den = 0.0, 0.0
    for b in bands:
        f = fluxes.get(b)
        e = errs.get(b)
        if f is not None and e is not None and math.isfinite(f) and math.isfinite(e) and e > 0.0:
            w = 1.0 / (e * e)
            num += w * f
            den += w
    if den <= 0.0:
        return 0.0
    return float(num / math.sqrt(den))
