"""
Publication-grade 300-DPI matplotlib figure renderer + strict Agg geometry audit
for Wave 8 Front 25 v2 (zero clipped lines/errorbars, zero text/legend/data overlaps,
North-up WCS-reprojected MINERVA stamps, exact JWST 3.0 UNRELIABLE_BIAS labels,
exact Capotauro z=31.8 vs BD comparison, exact MIDIS 0.326" SE saturated peak,
exact Castellano+25 Case 1 & MIDIS Table 3 UVLF points).
Pure numpy + scipy + matplotlib, zero warning suppression.
"""
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from aperture_engine import reproject_to_north_up


def _set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#333333",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
    })


def audit_figure_geometry(fig, name: str, dpi: int = 300) -> dict:
    """Strict Agg geometry audit: Line2D + LineCollection clipping, text/legend & legend/data overlaps, canvas bounds."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.bbox
    clipped_lines = 0
    for ax in fig.axes:
        if len(ax.images) > 0:
            continue
        ax_bb = ax.get_window_extent(renderer)
        tol = 3.0
        for ln in ax.get_lines():
            xd = np.asarray(ln.get_xdata(orig=False), dtype=np.float64)
            yd = np.asarray(ln.get_ydata(orig=False), dtype=np.float64)
            if len(xd) == 0:
                continue
            ok = np.isfinite(xd) & np.isfinite(yd)
            if not np.any(ok):
                continue
            pts = ln.get_transform().transform(np.column_stack([xd[ok], yd[ok]]))
            out = (
                (pts[:, 0] < ax_bb.x0 - tol) | (pts[:, 0] > ax_bb.x1 + tol)
                | (pts[:, 1] < ax_bb.y0 - tol) | (pts[:, 1] > ax_bb.y1 + tol)
            )
            if np.any(out):
                clipped_lines += int(np.sum(out))
        for coll in ax.collections:
            if hasattr(coll, "get_segments"):
                tr = coll.get_transform()
                for seg in coll.get_segments():
                    arr = np.asarray(seg, dtype=np.float64)
                    if arr.ndim == 2 and arr.shape[1] == 2 and np.all(np.isfinite(arr)):
                        pts = tr.transform(arr)
                        out = (
                            (pts[:, 0] < ax_bb.x0 - tol) | (pts[:, 0] > ax_bb.x1 + tol)
                            | (pts[:, 1] < ax_bb.y0 - tol) | (pts[:, 1] > ax_bb.y1 + tol)
                        )
                        if np.any(out):
                            clipped_lines += int(np.sum(out))

    legend_data_overlaps = 0
    for ax in fig.axes:
        if len(ax.images) > 0:
            continue
        leg = ax.get_legend()
        if leg is None or not leg.get_visible():
            continue
        lbb = leg.get_window_extent(renderer)
        for ln in ax.get_lines():
            xd = np.asarray(ln.get_xdata(orig=False), dtype=np.float64)
            yd = np.asarray(ln.get_ydata(orig=False), dtype=np.float64)
            if len(xd) <= 2:
                continue
            ok = np.isfinite(xd) & np.isfinite(yd)
            if not np.any(ok):
                continue
            pts = ln.get_transform().transform(np.column_stack([xd[ok], yd[ok]]))
            inside = (
                (pts[:, 0] >= lbb.x0) & (pts[:, 0] <= lbb.x1)
                & (pts[:, 1] >= lbb.y0) & (pts[:, 1] <= lbb.y1)
            )
            if np.any(inside):
                legend_data_overlaps += int(np.sum(inside))

    overlaps = 0
    for ax in fig.axes:
        if len(ax.images) > 0:
            continue
        boxes = []
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            boxes.append(("legend", leg.get_window_extent(renderer)))
        for txt in ax.texts:
            if txt.get_visible() and txt.get_text().strip():
                boxes.append((txt.get_text()[:24], txt.get_window_extent(renderer)))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                b1, b2 = boxes[i][1], boxes[j][1]
                ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
                iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
                if ix > 2.0 and iy > 2.0:
                    overlaps += 1

    out_of_canvas = 0
    for txt in fig.findobj(matplotlib.text.Text):
        if txt.get_visible() and txt.get_text().strip():
            bb = txt.get_window_extent(renderer)
            if bb.x0 < fig_bbox.x0 - 4.0 or bb.x1 > fig_bbox.x1 + 4.0 or bb.y0 < fig_bbox.y0 - 4.0 or bb.y1 > fig_bbox.y1 + 4.0:
                out_of_canvas += 1

    return {
        "figure": name,
        "dpi": dpi,
        "width_px": int(round(fig.get_figwidth() * dpi)),
        "height_px": int(round(fig.get_figheight() * dpi)),
        "clipped_line_vertices": clipped_lines,
        "text_legend_overlaps": overlaps,
        "legend_data_overlaps": legend_data_overlaps,
        "text_out_of_canvas": out_of_canvas,
        "status": "PASS" if (clipped_lines == 0 and overlaps == 0 and legend_data_overlaps == 0 and out_of_canvas == 0) else "CHECK",
    }


def render_fig1_minerva_refutations(
    inp_dir: Path,
    out_png: Path,
    minerva_results: dict,
    minerva_index: dict,
    fdb: dict,
    mom_16b_dchi2: float,
) -> dict:
    """Fig 1: 5x8 North-up WCS-reprojected MINERVA stamps + 5x1 competing-model SEDs."""
    _set_style()
    z_pm = np.load(inp_dir / "minerva_cosmos_permosaic_cutouts.npz")
    targets = [
        ("MoM-z14", "MoM-z14\n(z_spec=14.44\nPos. Control)", None),
        ("COSMOS_35731", "COSMOS_35731\n(z_pub=15.9;\nz_spec=3.65)", "F300M"),
        ("COSMOS_84213", "COSMOS_84213\n(z_pub=15.6;\nB.E2 Refut.)", "F250M"),
        ("COSMOS_107923", "COSMOS_107923\n(z_pub=16.3;\n0.12\" NE pk)", "F300M"),
        ("COSMOS_118438", "COSMOS_118438\n(z_pub=17.1;\n1/3 cln dth)", "F300M"),
    ]
    bands = ["F140M", "F162M", "F182M", "F210M", "F250M", "F300M", "F360M", "F460M"]
    lams = np.array([fdb[b]["lam_eff_um"] for b in bands], dtype=np.float64)

    fig = plt.figure(figsize=(17.5, 11.4), dpi=300)
    gs = GridSpec(5, 10, figure=fig, width_ratios=[1, 1, 1, 1, 1, 1, 1, 1, 0.28, 3.2], wspace=0.14, hspace=0.45, left=0.075, right=0.98, top=0.915, bottom=0.055)
    th = np.linspace(0.0, 2.0 * math.pi, 90)

    for ti, (tname, row_lbl, spike_b) in enumerate(targets):
        trec = minerva_results[tname]
        flx = trec["flux_raw_nJy"]
        err = trec["err_raw_nJy"]
        sed = trec["sed_raw"]
        mos_list = minerva_index[tname]["mosaics"]

        for bi, b in enumerate(bands):
            ax = fig.add_subplot(gs[ti, bi])
            # Reproject every contributing mosaic to exact North-up, East-left grid (0.0629"/px) before averaging!
            reps = []
            for m_ent in mos_list:
                if m_ent["filter"] != b:
                    continue
                ak = m_ent["key"]
                im_raw = z_pm[f"{ak}_img"]
                meta = z_pm[f"{ak}_meta"]
                cx_m, cy_m = float(meta[0]), float(meta[1])
                cd_m = meta[4:8].reshape(2, 2)
                reps.append(reproject_to_north_up(im_raw, cx_m, cy_m, cd_m, out_half=24, out_pix=0.0629))
            img = np.mean(reps, axis=0) if reps else np.zeros((49, 49), dtype=np.float64)
            ok = np.isfinite(img) & (img != 0.0)
            med = float(np.median(img[ok])) if np.any(ok) else 0.0
            mad = float(1.4826 * np.median(np.abs(img[ok] - med))) if np.any(ok) else 1.0
            mad = max(mad, 1e-6)
            ax.imshow(np.nan_to_num(img - med, nan=0.0), origin="lower", cmap="gray", vmin=-2.0 * mad, vmax=5.5 * mad, interpolation="nearest")
            ax.plot(24.0 + (0.14 / 0.0629) * np.cos(th), 24.0 + (0.14 / 0.0629) * np.sin(th), color="#00D4FF", lw=0.9)
            snr = flx[b] / err[b]
            is_spike = (b == spike_b)
            tcol = "#B91C1C" if is_spike else "#111111"
            ax.set_title(f"{b}\n{snr:+.1f}s", fontsize=7.5, color=tcol, fontweight="bold" if is_spike else "normal", pad=2.5)
            ax.set_xticks([]); ax.set_yticks([])
            if bi == 0:
                ax.set_ylabel(row_lbl, fontsize=7.7, fontweight="bold", labelpad=5)

        ax_s = fig.add_subplot(gs[ti, 9])
        ys = np.array([flx[b] for b in bands], dtype=np.float64)
        es = np.array([err[b] for b in bands], dtype=np.float64)
        m_hi = np.array([sed["best_hi_zge14p5_model_nJy"][b] for b in bands], dtype=np.float64)
        m_lo = np.array([sed["best_lo_model_nJy"][b] for b in bands], dtype=np.float64)

        ax_s.axhline(0.0, color="#999999", lw=0.7, ls=":")
        ax_s.plot(lams, m_hi, color="#1D4ED8", lw=1.4, ls="--", label=f"LBG z={sed['best_hi_zge14p5']['z']:.1f} (c2={sed['best_hi_zge14p5']['chi2']:.1f})")
        ax_s.plot(lams, m_lo, color="#B91C1C", lw=1.6, ls="-", label=f"Low-z z={sed['best_lo']['z']:.1f} (c2={sed['best_lo']['chi2']:.1f})")
        ax_s.errorbar(lams, ys, yerr=es, fmt="o", color="#111111", ms=4.2, elinewidth=1.0, capsize=2.0, zorder=5)
        y_min_d = float(np.min(ys - es))
        y_max_d = max(float(np.max(ys + es)), float(np.max(m_hi)), float(np.max(m_lo)))
        span = max(y_max_d - min(0.0, y_min_d), 18.0)
        y_lo = min(-6.0, y_min_d - 0.16 * span)
        y_hi = y_max_d + 0.50 * span
        ax_s.set_xlim(1.25, 4.95)
        ax_s.set_ylim(y_lo, y_hi)
        ax_s.set_ylabel("f_nu (nJy)", fontsize=7.8)
        if ti == 4:
            ax_s.set_xlabel("Observed Wavelength (um)", fontsize=8.2)
        if tname == "MoM-z14":
            title_s = f"8b MINERVA: dC2={sed['delta_chi2_lo_minus_z14p5']:+.1f} (16b w/ PRIMER: {mom_16b_dchi2:+.1f})"
        else:
            cd = trec["cal_dithers"]
            dinfo = f" | {spike_b} cln: {cd['n_clean_pos']}/{cd['n_clean_tot']}" if spike_b else ""
            alt_d = trec["sed_ee"]["delta_chi2_lo_minus_z14p5"]
            title_s = f"dC2={sed['delta_chi2_lo_minus_z14p5']:+.1f} (EE:{alt_d:+.1f}) | P={sed['p_z_gt_14p5']:.3f}{dinfo}"
        ax_s.set_title(title_s, fontsize=7.3, fontweight="bold", color="#1D4ED8" if tname == "MoM-z14" else "#B91C1C", pad=2.5)
        ax_s.legend(loc="upper left", frameon=True, framealpha=0.88, edgecolor="#CCCCCC", fontsize=6.6, handlelength=1.8, borderpad=0.3)

    fig.suptitle("PID 7814 MINERVA North-Up Reprojected 8-Medium-Band Audit: Per-Mosaic 9x9 Photometry & Stage-2 Clean Dithers", fontsize=11.5, fontweight="bold", y=0.972)
    rep = audit_figure_geometry(fig, out_png.name, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return rep


def render_fig2_controls_and_unreliable_bias(inp_dir: Path, out_png: Path, ctrl_results: dict, ms_forensics: dict, fdb: dict) -> dict:
    """Fig 2: Top 4 real-pixel benchmark controls (with Capotauro z<=36); Bottom full-precision DQ=4194308 UNRELIABLE_BIAS+JUMP forensics."""
    _set_style()
    fig = plt.figure(figsize=(15.5, 9.8), dpi=300)
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.15, 1.0], wspace=0.30, hspace=0.42, left=0.06, right=0.98, top=0.92, bottom=0.065)

    c_j = ctrl_results["JADES-GS-z14-0"]
    c_m = ctrl_results["MoM-z14"]
    c_c = ctrl_results["CEERS-93316"]
    c_b = ctrl_results["Capotauro"]
    ceers_f150_snr = c_c["flux_nJy"]["F150W"] / c_c["err_nJy"]["F150W"]

    ctrl_specs = [
        ("JADES-GS-z14-0", f"A. JADES-GS-z14-0 (z=14.32, {c_j['sed']['n_bands']}b)\nPASS: dC2={c_j['sed']['delta_chi2_lo_minus_hi']:+.1f} (z>=14.5: {c_j['sed']['delta_chi2_lo_minus_z14p5']:+.1f})", "#1D4ED8"),
        ("MoM-z14", f"B. MoM-z14 (z=14.44, {c_m['sed']['n_bands']}b)\nPASS: High-z wins by dC2={c_m['sed']['delta_chi2_lo_minus_hi']:+.1f}", "#1D4ED8"),
        ("CEERS-93316", f"C. CEERS-93316 (z=4.91, {c_c['sed']['n_bands']}b)\nREJECT: dC2={c_c['sed']['delta_chi2_lo_minus_hi']:+.1f} << 16 & F150W={ceers_f150_snr:+.1f}s", "#B91C1C"),
        ("Capotauro", f"D. Capotauro (z_hi<=36, {c_b['sed']['n_bands']}b)\nDEGEN: LBG z={c_b['sed']['best_hi']['z']:.1f} vs BD (needs PM)", "#7C2D12"),
    ]
    for ci, (cname, title, accent) in enumerate(ctrl_specs):
        ax = fig.add_subplot(gs[0, ci])
        crec = ctrl_results[cname]
        bs = sorted([b for b in crec["flux_nJy"] if b in fdb], key=lambda x: fdb[x]["lam_eff_um"])
        lams = np.array([fdb[b]["lam_eff_um"] for b in bs], dtype=np.float64)
        ys = np.array([crec["flux_nJy"][b] for b in bs], dtype=np.float64)
        es = np.array([crec["err_nJy"][b] for b in bs], dtype=np.float64)
        sed = crec["sed"]
        m_hi = np.array([sed["best_hi_model_nJy"][b] for b in bs], dtype=np.float64)
        m_lo = np.array([sed["best_lo_model_nJy"][b] for b in bs], dtype=np.float64)
        m_bd = np.array([sed["best_bd_model_nJy"][b] for b in bs], dtype=np.float64)

        ax.axhline(0.0, color="#999999", lw=0.7, ls=":")
        ax.plot(lams, m_hi, color="#1D4ED8", lw=1.5, ls="--", label=f"LBG z={sed['best_hi']['z']:.1f} (c2={sed['best_hi']['chi2']:.1f})")
        ax.plot(lams, m_lo, color="#B91C1C", lw=1.4, ls="-", label=f"Low-z z={sed['best_lo']['z']:.1f} (c2={sed['best_lo']['chi2']:.1f})")
        if cname == "Capotauro":
            ax.plot(lams, m_bd, color="#047857", lw=1.7, ls="-.", label=f"BD {sed['best_bd']['Teff_K']}K (c2={sed['best_bd']['chi2']:.1f})")
        ax.errorbar(lams, ys, yerr=es, fmt="o", color="#111111", ms=4.0, elinewidth=1.0, capsize=2.0, zorder=5)
        y_min_d = float(np.min(ys - es))
        y_max_d = max(float(np.max(ys + es)), float(np.max(m_hi)), float(np.max(m_lo)))
        span = max(y_max_d - min(0.0, y_min_d), 15.0)
        ax.set_xlim(0.75, 4.95)
        ax.set_ylim(min(-5.0, y_min_d - 0.14 * span), y_max_d + 0.48 * span)
        ax.set_xlabel("Observed Wavelength (um)", fontsize=8.0)
        if ci == 0:
            ax.set_ylabel("Aperture Flux f_nu (nJy)", fontsize=8.2)
        ax.set_title(title, fontsize=8.0, fontweight="bold", color=accent, pad=4)
        ax.legend(loc="upper left", frameon=True, framealpha=0.90, edgecolor="#CCCCCC", fontsize=6.6, borderpad=0.3)

    # Bottom row: Stage-2 _cal.fits DQ=4194308 (UNRELIABLE_BIAS + JUMP_DET; WARM=0, DO_NOT_USE=0) full-precision float32!
    wp = np.load(inp_dir / "ms0451_unreliable_bias_forensics.npz")
    th = np.linspace(0.0, 2.0 * math.pi, 90)

    ax = fig.add_subplot(gs[1, 0])
    im = np.asarray(wp["MS0451_LW_1335_F356W_3as"], dtype=np.float64)
    cx, cy, pix = wp["MS0451_LW_1335_center_xy"]
    mad = max(float(1.4826 * np.median(np.abs(im - np.median(im)))), 1e-6)
    ax.imshow(im - np.median(im), origin="lower", cmap="gray", vmin=-2 * mad, vmax=8 * mad, interpolation="nearest")
    ax.plot(cx + (0.14 / pix) * np.cos(th), cy + (0.14 / pix) * np.sin(th), color="#00D4FF", lw=1.1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("E. MS0451_LW_1335 F356W 3\"\n(Fake z=19.4, dC2=+25.3)", fontsize=8.2, fontweight="bold", color="#B91C1C")

    ax = fig.add_subplot(gs[1, 1])
    im15 = np.asarray(wp["MS0451_LW_1352_F356W_15as"] if False else wp["MS0451_LW_1335_F356W_15as"], dtype=np.float64)
    mad15 = max(float(1.4826 * np.median(np.abs(im15 - np.median(im15)))), 1e-6)
    ax.imshow(np.arcsinh((im15 - np.median(im15)) / (3.0 * mad15)), origin="lower", cmap="magma", interpolation="nearest")
    ax.plot(120, 120, "o", mfc="none", mec="#00D4FF", ms=10, mew=1.4)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("F. 15\" Context: 1-Dither Gap Edge\n(PID 5058 PA_V3=68.9 deg x 5 visits)", fontsize=8.2, fontweight="bold", color="#111111")

    for pi, (tag, v_hi, p_lbl) in enumerate([
        ("MS0451_LW_1335", 0.92, "G. Stage-2 _cal.fits 5x5 (1335)\nDQ=4194308 (UNREL_BIAS+JUMP)"),
        ("MS0451_LW_1352", 0.68, "H. Stage-2 _cal.fits 5x5 (1352)\nDQ=4194308 (UNREL_BIAS+JUMP)"),
    ]):
        ax = fig.add_subplot(gs[1, 2 + pi])
        sci5 = wp[f"{tag}_cal3_sci5x5"].astype(np.float64)
        dq5 = wp[f"{tag}_cal3_dq5x5"].astype(np.uint32)
        ax.imshow(sci5, origin="lower", cmap="inferno", vmin=0.08, vmax=v_hi, interpolation="nearest")
        for r in range(5):
            for c in range(5):
                col = "#000000" if sci5[r, c] > 0.45 * v_hi else "#FFFFFF"
                is_ub = bool(int(dq5[r, c]) & (1 << 22))
                lbl = f"{sci5[r, c]:.3f}\nUNREL\nBIAS" if is_ub else f"{sci5[r, c]:.3f}"
                ax.text(c, r, lbl, ha="center", va="center", color=col, fontsize=6.3 if is_ub else 6.8, fontweight="bold" if is_ub else "normal")
        ax.set_xticks(range(5)); ax.set_yticks(range(5))
        ax.set_xlabel("Detector dx (px)", fontsize=8.0)
        if pi == 0:
            ax.set_ylabel("Detector dy (px)", fontsize=8.0)
        ax.set_title(p_lbl, fontsize=8.1, fontweight="bold", color="#B91C1C")

    fig.suptitle("Real-Pixel Benchmark Controls (Top, Capotauro z<=36) & JWST 3.0 DQ=4194308 UNRELIABLE_BIAS+JUMP Hazard (Bottom)", fontsize=11.3, fontweight="bold", y=0.975)
    rep = audit_figure_geometry(fig, out_png.name, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return rep


def render_fig3_midis_and_uds81105(
    out_png: Path,
    midis_summary: dict,
    midis_pub: dict,
    uds_res: dict,
    uds_cal_dithers: dict,
    fdb: dict,
) -> dict:
    """Fig 3: Top Dec-2026 MIRAGE audit of MIDIS-z17/z25 (0.326" SE peak, o005/o009 split); Bottom UDS-81105 exact vs offset + Stage-2 MAD dithers."""
    _set_style()
    fig = plt.figure(figsize=(15.5, 9.4), dpi=300)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.08], wspace=0.28, hspace=0.42, left=0.065, right=0.975, top=0.915, bottom=0.075)

    # Panel A: MIDIS-z17-1 full Dec-2026 MIRAGE (recomputed from frozen pixels!) vs Perez-Gonzalez+2025 Table 2
    ax = fig.add_subplot(gs[0, 0])
    m1 = midis_summary["MIDIS-z17-1"]["combined_bands"]
    p1 = midis_pub["targets"]["MIDIS-z17-1"]
    bs = [b for b in ("F090W", "F115W", "F150W", "F200W", "F356W", "F444W") if b in m1]
    lams = np.array([fdb[b]["lam_eff_um"] for b in bs])
    ys = np.array([m1[b]["flux_nJy"] for b in bs])
    es = np.array([m1[b]["err_nJy"] for b in bs])
    ax.axhline(0.0, color="#999999", lw=0.7, ls=":")
    ax.errorbar(lams, ys, yerr=es, fmt="o", color="#1D4ED8", ms=5.5, elinewidth=1.3, capsize=2.5, label="PID 10202 MIRAGE (Dec 2026, 0.28\")")
    pl_l = [fdb["F277W"]["lam_eff_um"], fdb["F356W"]["lam_eff_um"], fdb["F444W"]["lam_eff_um"]]
    pl_f = [10.0 ** ((31.4 - p1[f"{b}_AB"]) / 2.5) for b in ("F277W", "F356W", "F444W")]
    pl_e = [pl_f[i] * p1[f"{b}_err"] / 1.0857 for i, b in enumerate(("F277W", "F356W", "F444W"))]
    ax.errorbar(np.array(pl_l) + 0.06, pl_f, yerr=pl_e, fmt="s", color="#D97706", ms=5.0, elinewidth=1.2, capsize=2.5, label="MIDIS+NGDEEP (PG+25 Table 2)")
    s_o005 = midis_summary["MIDIS-z17-1"]["o005_o009_f444_split"]
    pk_d = midis_summary["MIDIS-z17-1"]["o006_f356w_peak_dist_arcsec"]
    ax.annotate(f"o006 F356W:\nsat. peak {pk_d:.3f}\" SE", xy=(fdb["F356W"]["lam_eff_um"], m1["F356W"]["flux_nJy"]), xytext=(2.62, 4.10),
                fontsize=7.3, fontweight="bold", color="#92400E",
                arrowprops={"arrowstyle": "->", "color": "#92400E", "lw": 0.95})
    ax.set_xlim(0.70, 4.95)
    ax.set_ylim(-3.6, 5.9)
    ax.set_xlabel("Observed Wavelength (um)")
    ax.set_ylabel("Aperture Flux f_nu (nJy)")
    ax.set_title(f"A. MIDIS-z17-1: MIRAGE F444W (o005={s_o005['o005_nJy']:+.2f}, o009={s_o005['o009_nJy']:+.2f} nJy)", fontsize=8.8, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.90, edgecolor="#CCCCCC", fontsize=7.4)

    # Panel B: All 4 MIDIS targets F444W comparison (raw 0.28" MIRAGE vs Table 2)
    ax = fig.add_subplot(gs[0, 1])
    names = ["MIDIS-z17-1", "MIDIS-z17-2", "MIDIS-z17-3", "MIDIS-z25-1"]
    xidx = np.arange(len(names))
    mir_f4 = [midis_summary[n]["mirage_F444W_nJy"] for n in names]
    mir_e4 = [midis_summary[n]["mirage_F444W_err_nJy"] for n in names]
    pub_f4 = [midis_summary[n]["pub_F444W_nJy"] for n in names]
    pub_e4 = [pub_f4[i] * midis_pub["targets"][n]["F444W_err"] / 1.0857 for i, n in enumerate(names)]
    ax.axhline(0.0, color="#999999", lw=0.7, ls=":")
    ax.errorbar(xidx - 0.12, mir_f4, yerr=mir_e4, fmt="o", color="#1D4ED8", ms=6.0, elinewidth=1.4, capsize=3.0, label="Dec-2026 MIRAGE F444W (0.28\" raw)")
    ax.errorbar(xidx + 0.12, pub_f4, yerr=pub_e4, fmt="s", color="#D97706", ms=5.5, elinewidth=1.4, capsize=3.0, label="Published F444W (PG+25 Table 2)")
    ax.set_xticks(xidx)
    ax.set_xticklabels(["MIDIS-z17-1\n(F444=31.19)", "MIDIS-z17-2\n(F444=31.52)", "MIDIS-z17-3\n(F444=31.41*)", "MIDIS-z25-1\n(F444=30.60)"], fontsize=7.7)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(-5.4, 4.8)
    ax.set_ylabel("F444W Flux f_nu (nJy)")
    ax.set_title("B. Dec-2026 MIRAGE vs Table 2 F444W (*z17-3 29.22 AB is F277W)", fontsize=8.8, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.90, edgecolor="#CCCCCC", fontsize=7.4)

    # Panel C: UDS-81105 at EXACT reported (34.433302, -5.090253) (tagging F410M cleanly as PRIMER!)
    ax = fig.add_subplot(gs[1, 0])
    flx_u = uds_res["exact_coord"]["flux_nJy"]
    err_u = uds_res["exact_coord"]["err_nJy"]
    sed_u = uds_res["exact_coord"]["sed"]
    prog_u = uds_res["band_programs"]
    bs_u = sorted([b for b in flx_u if b in fdb], key=lambda x: fdb[x]["lam_eff_um"])
    l_u = np.array([fdb[b]["lam_eff_um"] for b in bs_u])
    y_u = np.array([flx_u[b] for b in bs_u])
    e_u = np.array([err_u[b] for b in bs_u])
    m_hi = np.array([sed_u["best_hi_zge14p5_model_nJy"][b] for b in bs_u])
    m_lo = np.array([sed_u["best_lo_model_nJy"][b] for b in bs_u])
    is_minerva = np.array([prog_u[b].startswith("MINERVA") for b in bs_u])

    ax.axhline(0.0, color="#999999", lw=0.7, ls=":")
    ax.plot(l_u, m_hi, color="#1D4ED8", lw=1.5, ls="--", label=f"LBG z={sed_u['best_hi_zge14p5']['z']:.1f} (c2={sed_u['best_hi_zge14p5']['chi2']:.1f})")
    ax.plot(l_u, m_lo, color="#B91C1C", lw=1.5, ls="-", label=f"Low-z z={sed_u['best_lo']['z']:.1f} (c2={sed_u['best_lo']['chi2']:.1f})")
    ax.errorbar(l_u[~is_minerva], y_u[~is_minerva], yerr=e_u[~is_minerva], fmt="o", color="#111111", ms=4.8, elinewidth=1.1, capsize=2.2, label="PRIMER (incl. F410M)", zorder=5)
    ax.errorbar(l_u[is_minerva], y_u[is_minerva], yerr=e_u[is_minerva], fmt="D", color="#047857", ms=4.5, elinewidth=1.1, capsize=2.2, label="MINERVA 8 medium bands", zorder=6)
    y_min_u = float(np.min(y_u - e_u))
    y_max_u = max(float(np.max(y_u + e_u)), float(np.max(m_hi)), float(np.max(m_lo)))
    sp_u = max(y_max_u - min(0.0, y_min_u), 20.0)
    ax.set_xlim(0.75, 4.95)
    ax.set_ylim(min(-14.0, y_min_u - 0.14 * sp_u), y_max_u + 0.50 * sp_u)
    ax.set_xlabel("Observed Wavelength (um)")
    ax.set_ylabel("Aperture Flux f_nu (nJy)")
    ax.set_title(f"C. UDS-81105 Exact Coord (B.E1): dC2={sed_u['delta_chi2_lo_minus_z14p5']:+.2f}, Blue={uds_res['exact_coord']['blue_6band_snr']:+.2f}s", fontsize=8.8, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.90, edgecolor="#CCCCCC", fontsize=7.0, ncol=2)

    # Panel D: UDS-81105 Stage-2 _cal.fits blank-aperture MAD dithers (clean vs DNU-flagged!)
    ax = fig.add_subplot(gs[1, 1])
    dbands = ["F140M", "F162M", "F182M", "F210M", "F250M", "F300M", "F360M", "F460M"]
    dx = np.arange(len(dbands))
    ax.axhline(0.0, color="#999999", lw=0.8, ls=":")
    ivws, ives = [], []
    all_y = []
    first_cln, first_dnu = True, True
    for i, b in enumerate(dbands):
        lst = uds_cal_dithers.get(b, [])
        cln = [x for x in lst if not x["has_central_dnu"]]
        use = cln if cln else lst
        fs_u = np.array([x["flux_nJy"] for x in use], dtype=np.float64)
        es_u = np.array([x["err_nJy"] for x in use], dtype=np.float64)
        ivw = float(np.sum(fs_u / (es_u ** 2)) / np.sum(1.0 / (es_u ** 2)))
        ive = float(1.0 / math.sqrt(float(np.sum(1.0 / (es_u ** 2)))))
        ivws.append(ivw); ives.append(ive)
        all_y.extend([ivw - ive, ivw + ive])
        offs = np.linspace(-0.18, 0.18, len(lst))
        for j, x in enumerate(lst):
            all_y.append(x["flux_nJy"])
            if x["has_central_dnu"]:
                ax.scatter([i + offs[j]], [x["flux_nJy"]], s=32, facecolors="none", edgecolors="#DC2626", lw=1.2, zorder=5,
                           label="Dither w/ central DO_NOT_USE" if first_dnu else None)
                first_dnu = False
            else:
                ax.scatter([i + offs[j]], [x["flux_nJy"]], s=26, color="#64748B", alpha=0.85, zorder=4,
                           label="Clean _cal.fits dither (blank-ap MAD)" if first_cln else None)
                first_cln = False
    ax.errorbar(dx, ivws, yerr=ives, fmt="s", color="#1D4ED8", ms=5.5, elinewidth=1.4, capsize=3.0, zorder=6, label="Clean dither inv-var mean")
    ax.axvspan(1.6, 2.4, color="#FEF3C7", alpha=0.60, zorder=1)
    f182_ivw, f182_ive = ivws[2], ives[2]
    n_f182_cln = sum(1 for x in uds_cal_dithers["F182M"] if not x["has_central_dnu"])
    y_lo_d = min(-42.0, float(np.min(all_y)) - 14.0)
    y_hi_d = max(56.0, float(np.max(all_y)) + 16.0)
    ax.annotate(f"F182M ({n_f182_cln}/3 clean):\n{f182_ivw:+.1f}+/-{f182_ive:.1f} nJy\n(inconclusive)", xy=(2.0, f182_ivw), xytext=(0.15, y_hi_d * 0.62),
                fontsize=7.3, fontweight="bold", color="#92400E",
                arrowprops={"arrowstyle": "->", "color": "#92400E", "lw": 0.95})
    ax.set_xticks(dx); ax.set_xticklabels(dbands, fontsize=8.0)
    ax.set_xlim(-0.55, 7.55)
    ax.set_ylim(y_lo_d, y_hi_d)
    ax.set_xlabel("MINERVA Medium Band (Visit jw07814002014)")
    ax.set_ylabel("Stage-2 _cal.fits Flux (nJy)")
    ax.set_title("D. UDS-81105 Stage-2 Dithers (Blank-Aperture MAD & DO_NOT_USE Mask)", fontsize=8.8, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.90, edgecolor="#CCCCCC", fontsize=6.9)

    fig.suptitle("Dec-2026 MIRAGE Pixel Audit of MIDIS-z17/z25 (Top) & UDS-81105 Exact-Coord + Stage-2 Forensics (Bottom)", fontsize=11.3, fontweight="bold", y=0.97)
    rep = audit_figure_geometry(fig, out_png.name, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return rep


def render_fig4_completeness_and_uvlf(out_png: Path, calib: dict, uvlf_limits: dict, midis_pub: dict) -> dict:
    """Fig 4: Real-mosaic flux-level recovery (incl. EE aperture loss) & Illustrative List-Level 95% CL UVLF Bounds."""
    _set_style()
    fig = plt.figure(figsize=(15.4, 6.6), dpi=300)
    gs = GridSpec(1, 2, figure=fig, wspace=0.25, left=0.065, right=0.975, top=0.88, bottom=0.12)

    # Panel A: Completeness at z=17-18 (with EE aperture-loss sensitivity curve!)
    ax = fig.add_subplot(gs[0, 0])
    ms = [27.0, 27.5, 28.0, 28.5, 29.0, 29.5]
    styles = [
        ("MINERVA_x_PRIMER_16band", "MINERVA x PRIMER (16b)", "#1D4ED8", "o"),
        ("MS0451_17ks_10band", "MS 0451-0305 (10b, 17 ks)", "#047857", "s"),
        ("MIRAGE_Dec2026_7band", "MIRAGE Dec-2026 (7b BB-only)", "#D97706", "^"),
    ]
    for sname, lbl, col, mk in styles:
        cg = calib[sname]["completeness"]
        c8 = [0.5 * (cg["17.0"][str(m)]["comp_dChi8"] + cg["18.0"][str(m)]["comp_dChi8"]) for m in ms]
        c16 = [0.5 * (cg["17.0"][str(m)]["comp_dChi16"] + cg["18.0"][str(m)]["comp_dChi16"]) for m in ms]
        ax.plot(ms, c8, color=col, lw=1.8, marker=mk, ms=5.5, ls="-", label=f"{lbl} (dC2>=8)")
        ax.plot(ms, c16, color=col, lw=1.2, marker=mk, ms=4.0, ls="--", alpha=0.72)
    # Illustrative point-source EE aperture-loss curve on MINERVA (dC2>=16)
    cg_ee = calib["MINERVA_x_PRIMER_16band"]["completeness_with_ee_loss"]
    c16_ee = [0.5 * (cg_ee["17.0"][str(m)]["comp_dChi16"] + cg_ee["18.0"][str(m)]["comp_dChi16"]) for m in ms]
    ax.plot(ms, c16_ee, color="#7C3AED", lw=1.3, marker="d", ms=4.0, ls=":", label="MINERVA w/ PSF EE loss (dC2>=16)")

    ax.axhline(0.5, color="#888888", lw=0.8, ls=":")
    tot_fp8 = sum(v["eelg_fp"]["fp_dChi8"] for v in calib.values())
    tot_fp16 = sum(v["eelg_fp"]["fp_dChi16"] for v in calib.values())
    tot_n = sum(v["eelg_fp"]["n"] for v in calib.values())
    ax.text(28.50, 0.48, f"Solid: dC2 >= 8\nDashed: dC2 >= 16\nEELG FP: {tot_fp8}/{tot_n} (>=8), {tot_fp16}/{tot_n} (>=16)\n(Coincident 0s m>=29)", fontsize=7.1,
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"})
    ax.set_xlim(26.85, 29.65)
    ax.set_ylim(-0.04, 1.07)
    ax.set_xlabel("Apparent UV Magnitude m_UV (AB)")
    ax.set_ylabel("Mean z = 17 to 18 Flux-Level Recovery")
    ax.set_title("A. Flux-Level Synthetic Recovery: Medium-Band Leverage & PSF EE Loss", fontsize=9.1, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.2)

    # Panel B: Illustrative List-Level 95% CL UVLF Bounds (volume-weighted, exact literature points!)
    ax = fig.add_subplot(gs[0, 1])
    muv_vals = np.array([row["M_UV"] for row in uvlf_limits["combined_z15_18_dChi8"]], dtype=np.float64)
    log_phi_c8 = np.array([row["log10_phi_95_upper"] for row in uvlf_limits["combined_z15_18_dChi8"]], dtype=np.float64)
    log_phi_b8 = np.array([row["log10_phi_95_upper"] for row in uvlf_limits["blank_fields_z15_18_dChi8"]], dtype=np.float64)
    log_phi_ms = np.array([row["log10_phi_95_upper"] for row in uvlf_limits["ms0451_z15_18_dChi8"]], dtype=np.float64)

    ax.errorbar(muv_vals, log_phi_c8, yerr=0.20, uplims=True, fmt="o-", color="#1D4ED8", lw=1.8, ms=5.6, capsize=3.2, label="Combined 3-Frontier (illustrative 95% CL)")
    ax.errorbar(muv_vals - 0.06, log_phi_b8, yerr=0.20, uplims=True, fmt="v-.", color="#7C3AED", lw=1.2, ms=4.8, capsize=2.8, alpha=0.85, label="Blank-Fields-Only (-0.06 mag shift)")
    ax.errorbar(muv_vals + 0.08, log_phi_ms, yerr=0.20, uplims=True, fmt="s--", color="#047857", lw=1.2, ms=4.8, capsize=2.8, alpha=0.85, label="MS 0451 unmagnified (+0.08 mag shift; no mu)")

    lit = midis_pub["uvlf_literature"]
    c1 = lit["castellano2025_case1"]
    m3 = lit["midis2025_table3"]
    ax.errorbar([c1["M_UV"]], [c1["log10_phi"]], yerr=[[c1["err_minus"]], [c1["err_plus"]]], fmt="D", color="#64748B", ms=5.5, capsize=3.0, label="Castellano+2025 Case 1 (z~16-17)")
    ax.errorbar([m3["M_UV"]], [m3["log10_phi"]], yerr=[[m3["err_minus"]], [m3["err_plus"]]], fmt="^", color="#D97706", ms=6.0, capsize=3.0, label="Perez-Gonzalez+2025 MIDIS Table 3")

    mx = np.linspace(-21.35, -18.15, 80)
    l_ratio = 10.0 ** (-0.4 * (mx - (-20.6)))
    phi_sch = 0.4 * math.log(10.0) * (10.0 ** -5.45) * (l_ratio ** (-2.1 + 1.0)) * np.exp(-l_ratio)
    lphi_mod = np.log10(np.maximum(phi_sch, 1e-12))
    ax.plot(mx, lphi_mod, color="#334155", lw=1.3, ls=":", label="Fiducial z=16 Schechter (M*=-20.6, a=-2.1)")

    ax.set_xlim(-22.1, -17.9)
    ax.set_xticks([-22.0, -21.5, -21.0, -20.5, -20.0, -19.5, -19.0, -18.5, -18.0])
    ax.set_ylim(-6.75, -2.35)
    ax.set_xlabel("Rest-Frame UV Absolute Magnitude M_UV (AB, z = 16.5)")
    ax.set_ylabel("log10 Phi_UV (Mpc^-3 mag^-1)")
    ax.set_title("B. Illustrative List-Level 95% CL UVLF Bounds (Shell-Volume Weighted)", fontsize=9.1, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.9)

    fig.suptitle("Flux-Level Synthetic Recovery & Illustrative List-Level z = 15 to 18 UVLF Upper Bounds", fontsize=11.4, fontweight="bold", y=0.965)
    rep = audit_figure_geometry(fig, out_png.name, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return rep
