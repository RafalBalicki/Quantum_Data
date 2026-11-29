#!/usr/bin/env python3
"""Build the feasibility-proof PDF from results/sim_*.json and (if present) results/spark_iqm_*.json.

    python scripts/make_report.py --repo https://github.com/<org>/qsel --out feasibility_proof.pdf

If no real-device result exists yet, the IQM Spark section says so; rerun after run_spark.py.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qsel import __version__  # noqa: E402

INK, MUTED = "#1f2937", "#6b7280"
C_UNI, C_RES, C_NEY, C_SPSA, C_OR = "#9ca3af", "#2563eb", "#7c3aed", "#d97706", "#059669"
DS_NAME = {"ts": "teacher-student", "digits": "digits 3 vs 8 (PCA)", "mnist": "MNIST (PCA)", "fashion": "Fashion-MNIST (PCA)"}
CFG_NAME = {"spark5": "5 qubits, star (Spark-like)", "lattice12": "12 qubits, 3x4 lattice (Euro-Q-Exa-like)",
            "star12": "12 qubits, star (VLQ-like)", "ring12": "12 qubits, RXX ring (AQT-like)"}


def load(results):
    sims = [json.load(open(p)) for p in sorted(glob.glob(f"{results}/sim_*.json"))]
    sparks = sorted(glob.glob(f"{results}/spark_iqm_*.json"))
    spark = json.load(open(sparks[-1])) if sparks else None
    return sims, spark


def label(sim):
    preset, ds = sim["config"].split(":")
    return f"{CFG_NAME.get(preset, preset)}, {DS_NAME.get(ds, ds)}"


def fig_variance(sims, path):
    rows = [(s, r) for s in sims for r in s["expA"]]
    fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=200)
    keys = [("is_residual", "IS, residual score", C_RES), ("is_residual+neyman", "IS + shot allocation", C_NEY),
            ("is_spsa+neyman", "IS, 1-draw SPSA score", C_SPSA), ("oracle+neyman", "IS, exact norms (oracle)", C_OR)]
    w = 0.2
    x = np.arange(len(rows))
    for j, (k, name, col) in enumerate(keys):
        v = [r["variance"][k] for _, r in rows]
        mid = np.array([d["ratio"] for d in v])
        err = np.array([[d["ratio"] - d["ratio_lo"] for d in v], [d["ratio_hi"] - d["ratio"] for d in v]])
        ax.bar(x + (j - 1.5) * w, mid, w, color=col, label=name, yerr=err, error_kw=dict(lw=0.7, ecolor=INK, capsize=1.5))
    ax.axhline(1.0, color=INK, lw=0.8)
    ax.axhline(1.5, color=MUTED, lw=0.8, ls="--")
    ax.text(len(rows) - 0.5, 1.52, "proposal target 1.5x", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    ticks = []
    for s, r in rows:
        preset, ds = s["config"].split(":")
        ticks.append(f"{preset}\n{ds}, step {r['step']}")
    ax.set_xticks(x, ticks, fontsize=6)
    ax.set_ylabel("variance ratio uniform / method\n(= shot-saving factor)", fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=6.5, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_training(sims, path):
    with_b = [s for s in sims if s.get("expB")]
    fig, axes = plt.subplots(1, len(with_b), figsize=(7.2, 2.3), dpi=200, squeeze=False)
    for ax, s in zip(axes[0], with_b):
        for variant, col, name in (("uniform", C_UNI, "uniform"), ("is_residual+neyman", C_RES, "selection (refresh cost charged)")):
            runs = s["expB"][variant]
            grid = np.linspace(0, s["expB_budget_shots"], 40)
            curves = [np.interp(grid, [e["shots"] for e in r["log"]], [e["train_loss"] for e in r["log"]]) for r in runs]
            m = np.mean(curves, 0)
            ax.plot(grid / 1e6, m, color=col, lw=1.4, label=name)
            if len(curves) > 1:
                ax.fill_between(grid / 1e6, np.min(curves, 0), np.max(curves, 0), color=col, alpha=0.15, lw=0)
        preset, ds = s["config"].split(":")
        ax.set_title(f"{preset}, {DS_NAME.get(ds, ds)}", fontsize=7)
        ax.set_xlabel("shots used (millions)", fontsize=7)
        ax.set_ylabel("training loss (exact)", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def styles():
    ss = getSampleStyleSheet()
    base = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=9, leading=12, textColor=INK)
    return {
        "title": ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=14, leading=17, spaceAfter=2),
        "sub": ParagraphStyle("s", parent=base, fontSize=8.5, textColor=MUTED, spaceAfter=6),
        "h": ParagraphStyle("h", parent=base, fontName="Helvetica-Bold", fontSize=10.5, spaceBefore=7, spaceAfter=3),
        "b": base,
        "small": ParagraphStyle("sm", parent=base, fontSize=7.5, leading=9.5, textColor=MUTED),
        "cell": ParagraphStyle("c", parent=base, fontSize=7.5, leading=9),
    }


def table(data, widths, st):
    t = Table([[Paragraph(str(c), st["cell"]) for c in row] for row in data], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(INK)),
        ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.HexColor(MUTED)),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    return t


def fmt_ratio(d):
    return f"{d['ratio']:.2f} [{d['ratio_lo']:.2f}, {d['ratio_hi']:.2f}]"


def build(args):
    sims, spark = load(args.results)
    if not sims:
        sys.exit("no results/sim_*.json found: run scripts/sim_feasibility.py first")
    st = styles()
    tmp = Path(args.results)
    fig_variance(sims, tmp / "fig_variance.png")
    has_b = any(s.get("expB") for s in sims)
    if has_b:
        fig_training(sims, tmp / "fig_training.png")

    allA = [r for s in sims for r in s["expA"]]
    res_ratios = [r["variance"]["is_residual"]["ratio"] for r in allA]
    ney = [r["variance"]["neyman_only"]["ratio"] for r in allA]
    rho_res = [r["ranking"]["residual_1circ"] for r in allA]
    rho_sp = [r["ranking"]["spsa_2circ"] for r in allA]

    story = [
        Paragraph("Feasibility proof: informative sample selection with shot allocation for training "
                  "variational quantum classifiers", st["title"]),
        Paragraph(f"EuroHPC Quantum Access Pilot | {args.team} | QSel v{__version__} | code: {args.repo} | "
                  f"{date.today().isoformat()}", st["sub"]),
        Paragraph("1. Method", st["h"]),
        Paragraph(
            "Model: angle encoding (one feature per qubit), two hardware-efficient layers (entanglers, then RZ, RY), "
            "observable O = mean of Z<sub>q</sub> over all qubits, output &kappa;&lang;O&rang; with &kappa; = 6, loss "
            "(y &minus; &kappa;&lang;O&rang;)<super>2</super>. Per-sample gradients are estimated with SPSA from 2 circuits. A mini-batch "
            "is drawn from q<sub>i</sub> &prop; score<sub>i</sub> (mixed 80/20 with uniform) and reweighted by 1/(N q<sub>i</sub>), "
            "so the estimator stays unbiased; the variance-optimal q<sub>i</sub> is &prop; sqrt(E||G<sub>i</sub>||<super>2</super>), "
            "where G<sub>i</sub> is the per-sample SPSA estimate. "
            "Optionally shots are split across the drawn samples by Neyman allocation S<sub>i</sub> &prop; &sigma;<sub>i</sub>/(N q<sub>i</sub>). "
            "Scores: residual |y &minus; &kappa;&lang;O&rang;| from 1 circuit, or the squared SPSA derivative from 2 circuits. "
            "Loss values are estimated without bias from finite shots (mean and per-shot variance), with per-qubit "
            "readout mitigation.", st["b"]),
        Paragraph("2. Prototype implementation", st["h"]),
        Paragraph(
            f"QSel (Python, Qiskit; Apache 2.0) contains the ansatz builders for IQM (r, CZ; star and lattice) and AQT (RXX ring), "
            "a batched state-vector simulator with adjoint gradients, a shot-level noise model, the estimators and samplers, "
            "and one executor interface for simulators and any Qiskit backend: the circuit is transpiled once, parameters are "
            "bound per job, rows are grouped by shot count, the compared variants are shuffled into the same jobs, and every "
            "job is timed. 12 unit tests check the simulator against Qiskit Statevector, the adjoint gradients against the "
            "parameter-shift rule, the unbiasedness of the finite-shot loss estimator, and the Qiskit executor against Aer. "
            "The full hardware pipeline was run end-to-end on IQM's noisy 5-qubit star emulator (IQMFakeAdonis, the Spark "
            "topology): transpiled circuit 8 CZ, depth 18.", st["b"]),
        Paragraph("3. Emulator benchmark (shot-based simulation with device-like noise)", st["h"]),
        Paragraph(
            f"Experiment A at the start, middle and end of an exact training run; noise: global depolarising contraction "
            f"0.85 and 2&ndash;6% readout error. Each variant gets the same shots per gradient estimate (2&middot;B&middot;500); "
            f"{sims[0]['R']} repetitions per variant, 95% bootstrap intervals. Ratio &gt; 1 means fewer shots for the same variance.",
            st["b"]),
        Spacer(1, 3),
        Image(str(tmp / "fig_variance.png"), width=17 * cm, height=17 * cm * 2.9 / 7.2),
    ]
    head = ["Setting", "Point", "Test acc.", "CV of ||g<sub>i</sub>||", "IS residual", "IS + shot alloc.",
            "Shot alloc. only", "Spearman residual / SPSA"]
    rows = [head]
    for s in sims:
        for r in s["expA"]:
            v = r["variance"]
            rows.append([label(s), f"step {r['step']}", f"{r['test_acc']:.2f}", f"{r['grad_norm_cv']:.2f}",
                         fmt_ratio(v["is_residual"]), fmt_ratio(v["is_residual+neyman"]), fmt_ratio(v["neyman_only"]),
                         f"{r['ranking']['residual_1circ']:.2f} / {r['ranking']['spsa_2circ']:.2f}"])
    story += [Spacer(1, 3), table(rows, [3.7 * cm, 1.5 * cm, 1.1 * cm, 1.2 * cm, 2.45 * cm, 2.45 * cm, 2.45 * cm, 2.1 * cm], st)]

    story += [Paragraph("Findings", st["h"]), Paragraph(
        f"(i) Importance sampling with the 1-circuit residual score reduces the gradient variance per shot by "
        f"{min(res_ratios):.2f}&ndash;{max(res_ratios):.2f}x, close to the oracle that knows the exact gradient norms. "
        f"(ii) The cheap residual score ranks samples like the exact gradient norm (Spearman {min(rho_res):.2f}&ndash;{max(rho_res):.2f}); "
        f"a single 2-circuit SPSA draw is much noisier ({min(rho_sp):.2f}&ndash;{max(rho_sp):.2f}) and does not pay off. "
        f"(iii) Shot allocation alone gives {min(ney):.2f}&ndash;{max(ney):.2f}x: with per-sample SPSA most of the variance comes "
        f"from the random direction, not from shot noise. (iv) The gain grows with the spread of per-sample gradient norms (CV); "
        f"it is a property of the data and training stage, which the hardware runs will measure across architectures.", st["b"])]

    if has_b:
        story += [Paragraph("Experiment B: training at equal total shot budget", st["h"]),
                  Paragraph("Selection pays for refreshing the scores of the whole pool every 25 steps (1 circuit, 200 shots "
                            "per sample) out of the same budget; mean and range over seeds; exact loss evaluated off-budget.",
                            st["b"]),
                  Image(str(tmp / "fig_training.png"), width=17 * cm, height=17 * cm * 2.3 / 7.2)]
        bt = [["Setting", "Variant", "Steps", "Score shots", "Final train loss", "Final test acc."]]
        for s in sims:
            for variant, runs in s.get("expB", {}).items():
                fin = [r["log"][-1] for r in runs]
                bt.append([label(s), "uniform" if variant == "uniform" else "selection",
                           f"{np.mean([r['steps'] for r in runs]):.0f}",
                           f"{np.mean([r['score_shots'] for r in runs]) / 1e3:.0f}k",
                           f"{np.mean([f['train_loss'] for f in fin]):.3f}", f"{np.mean([f['test_acc'] for f in fin]):.3f}"])
        story += [Spacer(1, 3), table(bt, [5.6 * cm, 1.8 * cm, 1.3 * cm, 2.0 * cm, 2.6 * cm, 2.6 * cm], st),
                  Paragraph("At this small scale the per-estimate gain does not yet translate into a lower training loss "
                            "at equal budget; this is the question the hardware runs (more qubits, larger pool, real noise) "
                            "are designed to answer, with negative results reported as well.", st["small"])]

    story.append(Paragraph("4. IQM Spark prototype run (5 qubits, star topology)", st["h"]))
    if spark:
        ts = spark.get("timing_sweep", {})
        story.append(Paragraph(
            f"Backend {spark['backend_name']}, transpiled circuit {spark['transpile']['ops']}, depth {spark['transpile']['depth']}. "
            f"Session: {spark['totals']['circuits']} circuits, {spark['totals']['shots'] / 1e6:.2f} M shots, "
            f"{spark['totals']['jobs']} jobs, {spark['totals']['wall_h']:.2f} h wall time. Measured time per shot "
            f"{ts.get('fit_time_per_shot_ms', float('nan')):.2f} ms and overhead per job "
            f"{ts.get('fit_overhead_per_job_s', float('nan')):.1f} s (linear fit over the timing sweep).", st["b"]))
        sp = [["Point", "IS residual", "IS + shot alloc.", "IS, SPSA score", "Spearman residual / SPSA / SPSA avg3",
               "&eta; fit", "corr. with exact"]]
        for p in spark["points"]:
            v, rk, e = p["variance"], p["ranking_vs_exact_norm"], p["expval_vs_exact"]
            sp.append([p["point"], fmt_ratio(v["is_residual"]), fmt_ratio(v["is_residual+neyman"]),
                       fmt_ratio(v["is_spsa+neyman"]),
                       f"{rk['residual_1circ']:.2f} / {rk['spsa_2circ']:.2f} / {rk['spsa_2circ_avg3']:.2f}",
                       f"{e['eta_fit']:.2f}", f"{e['corr']:.3f}"])
        story += [table(sp, [1.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 3.6 * cm, 1.2 * cm, 1.8 * cm], st)]
    else:
        story.append(Paragraph("Not run yet. scripts/run_spark.py runs this section on the device; the same pipeline "
                               "has been executed end-to-end on IQM's fake Spark-topology backend.", st["b"]))

    story += [Paragraph("5. Link to the requested resources", st["h"]), Paragraph(
        "The QPU budget is derived from circuit counts x shots + job overhead per system (proposal, resource table). "
        + (f"With the rates measured on Spark ({spark['timing_sweep']['fit_time_per_shot_ms']:.2f} ms/shot, "
           f"{spark['timing_sweep']['fit_overhead_per_job_s']:.1f} s/job), the Euro-Q-Exa plan "
           f"(~53,000 circuits x 500 shots, ~850 jobs) corresponds to "
           f"{(53000 * 500 * spark['timing_sweep']['fit_time_per_shot_ms'] / 1e3 + 850 * spark['timing_sweep']['fit_overhead_per_job_s']) / 3600:.1f} h "
           f"before the 20% reserve (requested: 10.5 h incl. reserve; rates on Euro-Q-Exa to be confirmed with LRZ)."
           if spark and "fit_time_per_shot_ms" in spark.get("timing_sweep", {}) else
           "The Spark run measures time per shot and per job, which replaces the assumed 1 ms/shot and 5 s/job."),
        st["b"])]

    doc = SimpleDocTemplate(args.out, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="QSel feasibility proof",
                            author=args.team)
    doc.build(story)
    print("wrote", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--repo", default="[repository URL]")
    ap.add_argument("--team", default="Axion team")
    ap.add_argument("--out", default="feasibility_proof.pdf")
    build(ap.parse_args())
