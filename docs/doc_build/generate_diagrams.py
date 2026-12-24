"""
PlantGuard AI — Diagram & Logo Asset Generator for FYP Documentation
Generates the unmodified college logo crop and all 23 publication-grade (250 DPI)
diagrams inside `docs/doc_build/`. Read-only with respect to all project directories.
"""

import os
import math
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUILD_DIR = os.path.dirname(os.path.abspath(__file__))
DIAG_DIR = os.path.join(BUILD_DIR, "diagrams")
os.makedirs(DIAG_DIR, exist_ok=True)

LOGO_OUT = os.path.join(BUILD_DIR, "college_logo.png")
UPLOADED_LOGO_SRC = os.environ.get("PLANTGUARD_LOGO_SRC", LOGO_OUT)

# Cohesive PlantGuard AI Academic Palette
DARK_GREEN = "#14532D"
MED_GREEN = "#15803D"
LIGHT_GREEN = "#DCFCE7"
PALE_GREEN = "#F0FDF4"
EMERALD = "#16A34A"
SLATE_DARK = "#0F172A"
SLATE_MED = "#334155"
SLATE_LIGHT = "#F1F5F9"
SLATE_BORDER = "#94A3B8"
NAVY = "#1E3A5F"
LIGHT_BLUE = "#E0F2FE"
AMBER = "#B45309"
LIGHT_AMBER = "#FEF3C7"
CRIMSON = "#B91C1C"
LIGHT_RED = "#FEE2E2"
PURPLE = "#6D28D9"
LIGHT_PURPLE = "#EDE9FE"
WHITE = "#FFFFFF"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = SLATE_BORDER
DPI = 250


def extract_college_logo():
    """Extracts the exact circular college crest cleanly above the text lines."""
    if os.path.abspath(UPLOADED_LOGO_SRC) == os.path.abspath(LOGO_OUT) and os.path.isfile(LOGO_OUT):
        print(f"[OK] Using existing college logo -> {LOGO_OUT}")
        return
    if not os.path.isfile(UPLOADED_LOGO_SRC):
        raise FileNotFoundError(
            f"Logo source not found: {UPLOADED_LOGO_SRC}. Set PLANTGUARD_LOGO_SRC to regenerate."
        )
    im = Image.open(UPLOADED_LOGO_SRC).convert("RGB")
    arr = np.array(im)
    # Crest occupies rows ~107..364; text starts at row 401. Cut cleanly at y=380.
    crest_region = arr[:380, :, :]
    nonwhite = (crest_region < 245).any(axis=2)
    ys = np.where(nonwhite.any(axis=1))[0]
    xs = np.where(nonwhite.any(axis=0))[0]
    pad = 10
    y0 = max(0, int(ys[0]) - pad)
    y1 = min(380, int(ys[-1]) + pad)
    x0 = max(0, int(xs[0]) - pad)
    x1 = min(im.width, int(xs[-1]) + pad)
    cropped = im.crop((x0, y0, x1, y1))
    cropped.save(LOGO_OUT, format="PNG")
    print(f"[OK] Extracted unmodified college logo -> {LOGO_OUT} ({cropped.size})")


def save_fig(fig, name):
    path = os.path.join(DIAG_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=WHITE, pad_inches=0.18)
    plt.close(fig)
    print(f"[OK] {name}")


def box(ax, x, y, w, h, text, fc=WHITE, ec=SLATE_DARK, lw=1.4, fontsize=8.5,
        tc=SLATE_DARK, bold=False, radius=0.02, va="center", ha="center", zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(patch)
    tx = x + w / 2 if ha == "center" else (x + 0.015 if ha == "left" else x + w - 0.015)
    ty = y + h / 2 if va == "center" else (y + h - 0.018 if va == "top" else y + 0.015)
    ax.text(
        tx, ty, text, ha=ha, va=va, fontsize=fontsize,
        color=tc, fontweight="bold" if bold else "normal",
        zorder=zorder + 1, linespacing=1.25
    )
    return patch


def arrow(ax, x1, y1, x2, y2, color=SLATE_MED, lw=1.4, style="-|>", ls="-",
          rad=0.0, label=None, lx=None, ly=None, fontsize=7.5, lcolor=SLATE_DARK, zorder=4):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=12,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder
    )
    ax.add_patch(a)
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2
        my = ly if ly is not None else (y1 + y2) / 2
        ax.text(
            mx, my, label, ha="center", va="center", fontsize=fontsize, color=lcolor,
            bbox=dict(boxstyle="round,pad=0.15", facecolor=WHITE, edgecolor="none", alpha=0.88),
            zorder=zorder + 1
        )


def stick_actor(ax, x, y, label, color=DARK_GREEN, scale=1.0):
    r = 0.022 * scale
    circ = patches.Circle((x, y + 0.065 * scale), r, fc=WHITE, ec=color, lw=1.8, zorder=4)
    ax.add_patch(circ)
    ax.plot([x, x], [y + 0.043 * scale, y - 0.015 * scale], color=color, lw=1.8, zorder=4)
    ax.plot([x - 0.025 * scale, x + 0.025 * scale], [y + 0.026 * scale, y + 0.026 * scale], color=color, lw=1.8, zorder=4)
    ax.plot([x, x - 0.022 * scale], [y - 0.015 * scale, y - 0.055 * scale], color=color, lw=1.8, zorder=4)
    ax.plot([x, x + 0.022 * scale], [y - 0.015 * scale, y - 0.055 * scale], color=color, lw=1.8, zorder=4)
    ax.text(x, y - 0.078 * scale, label, ha="center", va="top", fontsize=8.5, fontweight="bold", color=SLATE_DARK)


# ==============================================================================
# 1. SYSTEM ARCHITECTURE (Chapter 1)
# ==============================================================================
def make_fig_1_1_architecture():
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "PlantGuard AI — Layered System Architecture",
            ha="center", va="top", fontsize=14, fontweight="bold", color=DARK_GREEN)
    ax.text(0.5, 0.915, "End-to-End Multi-Crop Leaf Disease Detection Pipeline (71 Classes | PyTorch EfficientNet-B0)",
            ha="center", va="top", fontsize=9.5, color=SLATE_MED)

    layers = [
        (0.75, "1. Presentation Layer\n(frontend/templates & static)", "#1E3A5F", "#EFF6FF",
         ["HTML5 SPA + Multi-Route\n(home, workspace, about, faq)",
          "Vanilla CSS3 Glassmorphism\n& Font Awesome 6.5 Icons",
          "script.js (Drag-Drop, FileReader,\nFetch API, Top-3 & Toasts)"]),
        (0.58, "2. Flask REST API Layer\n(backend/app.py)", "#14532D", "#F0FDF4",
         ["POST /api/predict\n(Multipart Upload, 16 MB Cap)",
          "GET /api/stats & /api/history\n(In-Memory Session Telemetry)",
          "POST /api/contact\n(SMTP Email Notification)"]),
        (0.41, "3. Preprocessing Engine\n(backend/model_engine.py)", "#0F766E", "#F0FDFA",
         ["PIL Decode & Validation\n(JPG, PNG, WEBP, BMP)",
          "ImageOps.exif_transpose()\n& RGB 3-Channel Conversion",
          "Resize((224,224)) + ToTensor\n+ ImageNet Mean/Std Norm"]),
        (0.24, "4. Deep Learning Core\n(PyTorch EfficientNet-B0)", "#B45309", "#FFFBEB",
         ["EfficientNet-B0 Backbone\n(4,098,499 Params, 360 Keys)",
          "71-Class Linear Head (1280→71)\nSoftmax + Top-3 Extraction",
          "Balanced Paren Label Parser\n& Treatment Generator"]),
        (0.07, "5. Verified Assets & Audit\n(Models & Dataset Store)", "#4338CA", "#EEF2FF",
         ["plantguard_efficientnet.pth\n(Epoch 8 Best | 96.96% Test Acc)",
          "class_names.json (71 Classes)\n20 Crops + Unknown Disease",
          "dataset_processed/ (26,494 Imgs)\nZero Leakage | K=280 Sampler"]),
    ]

    for y, title, hc, bg, cards in layers:
        box(ax, 0.02, y, 0.23, 0.125, title, fc=hc, ec=hc, tc=WHITE, fontsize=8.3, bold=True, radius=0.015)
        card_w = 0.225
        for idx, ctext in enumerate(cards):
            cx = 0.275 + idx * 0.24
            box(ax, cx, y + 0.008, card_w, 0.11, ctext, fc=bg, ec=hc, lw=1.2, tc=SLATE_DARK, fontsize=7.8, radius=0.014)
        if y > 0.10:
            arrow(ax, 0.62, y - 0.003, 0.62, y - 0.042, color=hc, lw=1.8)

    save_fig(fig, "fig_1_1_architecture.png")


# ==============================================================================
# 2. GANTT CHART (Chapter 1)
# ==============================================================================
def make_fig_1_2_gantt():
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    tasks = [
        ("A. Requirements & Feasibility", 0, 3, "#1E3A5F"),
        ("B. Dataset Collection (28,315 Imgs)", 0, 6, "#14532D"),
        ("D. System Architecture & UI Design", 3, 5, "#2563EB"),
        ("C. Dataset Audit & Cleaning (Ph 0-6)", 6, 6, "#15803D"),
        ("G. Flask Backend & SPA Frontend", 8, 7, "#0D9488"),
        ("E. EfficientNet-B0 Colab Fine-Tuning", 12, 6, "#B45309"),
        ("F. Evaluation & Test Verification", 18, 4, "#D97706"),
        ("H. End-to-End Integration & Fixes", 22, 4, "#7C3AED"),
        ("I. IEEE 829 Testing & Remediation", 26, 3, "#DC2626"),
        ("J. Final Documentation & Defense", 29, 3, "#0F172A"),
    ]
    tasks = list(reversed(tasks))
    y_pos = np.arange(len(tasks))

    for i, (label, start, dur, color) in enumerate(tasks):
        ax.barh(i, dur, left=start, height=0.58, color=color, alpha=0.92, edgecolor=WHITE, linewidth=1.2)
        ax.text(start + dur / 2, i, f"W{start+1}–W{start+dur} ({dur}w)",
                ha="center", va="center", color=WHITE, fontsize=7.8, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([t[0] for t in tasks], fontsize=8.8, fontweight="bold", color=SLATE_DARK)
    ax.set_xlim(0, 33)
    ax.set_xticks(range(0, 33, 2))
    ax.set_xticklabels([f"W{w}" for w in range(0, 33, 2)], fontsize=8.3)
    ax.set_xlabel("Project Timeline (32 Weeks — Two Academic Semesters, Feb 2026 – Dec 2026)", fontsize=9.5, fontweight="bold", color=SLATE_DARK)
    ax.set_title("PlantGuard AI — 32-Week Project Gantt Chart (Critical Path = 32 Weeks)",
                 fontsize=12.5, fontweight="bold", color=DARK_GREEN, pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.4, color=SLATE_BORDER)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "fig_1_2_gantt.png")


# ==============================================================================
# 3. CPM NETWORK DIAGRAM (Chapter 2) — Mathematically Verified
# ==============================================================================
def compute_cpm():
    # Verified 32-week schedule matching Gantt & Feasibility
    acts = [
        ("A", "Req. & Feasibility", [], 3),
        ("B", "Dataset Acquisition", [], 6),
        ("C", "Audit & Cleaning", ["B"], 6),
        ("D", "Arch & UI Design", ["A"], 5),
        ("E", "Colab Fine-Tuning", ["C", "D"], 6),
        ("F", "Model Evaluation", ["E"], 4),
        ("G", "Web App Dev", ["D"], 7),
        ("H", "System Integration", ["F", "G"], 4),
        ("I", "IEEE 829 Testing", ["H"], 3),
        ("J", "Docs & Defense", ["I"], 3),
    ]
    es, ef = {}, {}
    succ = {a[0]: [] for a in acts}
    dur_map = {a[0]: a[3] for a in acts}
    preds_map = {a[0]: a[2] for a in acts}
    for aid, _, preds, d in acts:
        es[aid] = max((ef[p] for p in preds), default=0)
        ef[aid] = es[aid] + d
        for p in preds:
            succ[p].append(aid)
    proj_dur = max(ef.values())
    ls, lf = {}, {}
    for aid, _, _, d in reversed(acts):
        lf[aid] = min((ls[s] for s in succ[aid]), default=proj_dur)
        ls[aid] = lf[aid] - d
    rows = []
    for aid, name, preds, d in acts:
        ts = ls[aid] - es[aid]
        fs = (min((es[s] for s in succ[aid]), default=proj_dur) - ef[aid])
        rows.append({
            "id": aid, "name": name, "preds": preds, "dur": d,
            "es": es[aid], "ef": ef[aid], "ls": ls[aid], "lf": lf[aid],
            "ts": ts, "fs": fs, "critical": (ts == 0)
        })
    assert proj_dur == 32, f"Expected 32 weeks, got {proj_dur}"
    return rows, proj_dur


def make_fig_2_1_cpm_network():
    rows, proj_dur = compute_cpm()
    rmap = {r["id"]: r for r in rows}

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "PlantGuard AI — Critical Path Method (CPM) Activity-on-Node Network Diagram",
            ha="center", va="top", fontsize=13, fontweight="bold", color=DARK_GREEN)
    ax.text(0.5, 0.905, f"Critical Path: B → C → E → F → H → I → J  |  Minimum Project Duration = {proj_dur} Weeks",
            ha="center", va="top", fontsize=9.2, color=CRIMSON, fontweight="bold")

    nw, nh = 0.112, 0.22
    coords = {
        "START": (0.012, 0.44),
        "B": (0.10, 0.63), "C": (0.235, 0.63), "E": (0.37, 0.63), "F": (0.505, 0.63),
        "A": (0.10, 0.23), "D": (0.235, 0.23), "G": (0.43, 0.23),
        "H": (0.64, 0.43), "I": (0.765, 0.43), "J": (0.885, 0.43),
    }

    # Start circle
    box(ax, 0.012, 0.45, 0.062, 0.12, "START\nW0", fc=SLATE_DARK, ec=SLATE_DARK, tc=WHITE, fontsize=7.8, bold=True, radius=0.02)

    short_names = {
        "A": "Req. &\nFeasibility", "B": "Dataset\nAcquisition", "C": "Audit &\nCleaning",
        "D": "Arch & UI\nDesign", "E": "Colab\nFine-Tuning", "F": "Model\nEvaluation",
        "G": "Web App\nDev", "H": "System\nIntegration", "I": "IEEE 829\nTesting",
        "J": "Docs &\nDefense",
    }
    for aid, (x, y) in coords.items():
        if aid == "START":
            continue
        r = rmap[aid]
        fc = LIGHT_RED if r["critical"] else LIGHT_BLUE
        ec = CRIMSON if r["critical"] else NAVY
        lw = 2.0 if r["critical"] else 1.3
        txt = (
            f"{aid}: {short_names[aid]}\n"
            f"Dur:{r['dur']}w | TS:{r['ts']}w\n"
            f"ES:{r['es']}  EF:{r['ef']}\n"
            f"LS:{r['ls']}  LF:{r['lf']}"
        )
        box(ax, x, y, nw, nh, txt, fc=fc, ec=ec, lw=lw, tc=SLATE_DARK, fontsize=6.6, bold=r["critical"], radius=0.012)

    edges = [
        ("START", "B", True), ("START", "A", False),
        ("B", "C", True), ("C", "E", True), ("E", "F", True),
        ("A", "D", False), ("D", "E", False), ("D", "G", False),
        ("F", "H", True), ("G", "H", False), ("H", "I", True), ("I", "J", True)
    ]
    for u, v, crit in edges:
        if u == "START":
            x1, y1 = 0.078, 0.51
        else:
            x1, y1 = coords[u][0] + nw + 0.004, coords[u][1] + nh / 2
        x2, y2 = coords[v][0] - 0.004, coords[v][1] + nh / 2
        arrow(ax, x1, y1, x2, y2, color=CRIMSON if crit else NAVY, lw=2.0 if crit else 1.3)

    # Legend
    box(ax, 0.03, 0.03, 0.30, 0.085, "Red Border/Arrows = Critical Path (TS = 0)", fc=LIGHT_RED, ec=CRIMSON, lw=1.6, fontsize=8, bold=True)
    box(ax, 0.36, 0.03, 0.33, 0.085, "Blue Border/Arrows = Non-Critical (TS > 0)", fc=LIGHT_BLUE, ec=NAVY, lw=1.3, fontsize=8, bold=True)
    box(ax, 0.72, 0.03, 0.25, 0.085, "ES/EF = Early Start/Finish\nLS/LF = Late Start/Finish", fc=SLATE_LIGHT, ec=SLATE_BORDER, lw=1.0, fontsize=7.5)

    save_fig(fig, "fig_2_1_cpm_network.png")


# ==============================================================================
# 4 & 5. USE CASE DIAGRAMS (Chapter 3)
# ==============================================================================
def make_fig_3_1_usecase_highlevel():
    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "High-Level Use Case Diagram — PlantGuard AI",
            ha="center", va="top", fontsize=13, fontweight="bold", color=DARK_GREEN)

    # System Boundary
    rect = FancyBboxPatch((0.22, 0.08), 0.56, 0.80, boxstyle="round,pad=0.01,rounding_size=0.02",
                          fc=PALE_GREEN, ec=DARK_GREEN, lw=2.0, zorder=1)
    ax.add_patch(rect)
    ax.text(0.50, 0.855, "PlantGuard AI Web Application", ha="center", va="top",
            fontsize=10.5, fontweight="bold", color=DARK_GREEN)

    stick_actor(ax, 0.09, 0.52, "Farmer /\nEnd User", DARK_GREEN, scale=1.15)
    stick_actor(ax, 0.90, 0.52, "Agronomy Team /\nSMTP Service", NAVY, scale=1.15)

    ucs = [
        (0.50, 0.75, "UC-01: Upload Leaf Image"),
        (0.50, 0.64, "UC-03: Classify Leaf Disease (71 Classes)"),
        (0.50, 0.53, "UC-04: View Diagnosis & Treatment"),
        (0.50, 0.42, "UC-05: Inspect Top-3 Confidence Scores"),
        (0.50, 0.31, "UC-07: View / Manage Session History"),
        (0.50, 0.20, "UC-09: Submit Contact / Feedback"),
    ]
    for cx, cy, lbl in ucs:
        el = patches.Ellipse((cx, cy), 0.46, 0.085, fc=WHITE, ec=MED_GREEN, lw=1.5, zorder=3)
        ax.add_patch(el)
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=8.5, fontweight="bold", color=SLATE_DARK, zorder=4)
        ax.plot([0.135, cx - 0.23], [0.54, cy], color=SLATE_MED, lw=1.2, zorder=2)

    ax.plot([0.73, 0.855], [0.20, 0.52], color=NAVY, lw=1.3, zorder=2)
    save_fig(fig, "fig_3_1_usecase_highlevel.png")


def make_fig_3_2_usecase_analysis():
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Analysis-Level Use Case Diagram — PlantGuard AI (<<include>> & <<extend>>)",
            ha="center", va="top", fontsize=12.5, fontweight="bold", color=DARK_GREEN)

    rect = FancyBboxPatch((0.18, 0.06), 0.78, 0.83, boxstyle="round,pad=0.01,rounding_size=0.02",
                          fc=PALE_GREEN, ec=DARK_GREEN, lw=2.0, zorder=1)
    ax.add_patch(rect)
    ax.text(0.57, 0.865, "PlantGuard AI Diagnostic Subsystem", ha="center", va="top",
            fontsize=10.5, fontweight="bold", color=DARK_GREEN)

    stick_actor(ax, 0.08, 0.50, "Farmer /\nEnd User", DARK_GREEN, scale=1.15)

    def ellipse_node(cx, cy, w, h, lbl, fc=WHITE, ec=MED_GREEN):
        el = patches.Ellipse((cx, cy), w, h, fc=fc, ec=ec, lw=1.4, zorder=3)
        ax.add_patch(el)
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=7.8, fontweight="bold", color=SLATE_DARK, zorder=4)

    # Left column primary use cases
    ellipse_node(0.36, 0.73, 0.28, 0.095, "UC-01: Upload Leaf Image\n(Drag-Drop / Browse)")
    ellipse_node(0.36, 0.52, 0.28, 0.095, "UC-03: Classify Leaf Disease\n(EfficientNet-B0)")
    ellipse_node(0.36, 0.31, 0.28, 0.095, "UC-04: Display Result &\nTreatment Plan")
    ellipse_node(0.36, 0.14, 0.28, 0.085, "UC-08: Navigate Pages &\nWorkflow Demo")

    # Right column included/extended use cases
    ellipse_node(0.76, 0.78, 0.30, 0.09, "UC-02: Validate, EXIF-Fix\n& Resize(224x224)", fc=LIGHT_BLUE, ec=NAVY)
    ellipse_node(0.76, 0.62, 0.30, 0.09, "UC-06: Reject Invalid /\nCorrupted File (HTTP 400)", fc=LIGHT_RED, ec=CRIMSON)
    ellipse_node(0.76, 0.46, 0.30, 0.09, "UC-05: Compute Softmax\n& Top-3 Confidence", fc=LIGHT_BLUE, ec=NAVY)
    ellipse_node(0.76, 0.30, 0.30, 0.09, "Parse Nested Class Label\n& Unknown Disease Flag", fc=LIGHT_AMBER, ec=AMBER)
    ellipse_node(0.76, 0.14, 0.30, 0.09, "UC-07: Append In-Memory\nScan History (/api/history)", fc=LIGHT_BLUE, ec=NAVY)

    for cy in (0.73, 0.52, 0.31, 0.14):
        ax.plot([0.125, 0.22], [0.52, cy], color=SLATE_MED, lw=1.2, zorder=2)

    arrow(ax, 0.50, 0.75, 0.61, 0.78, color=NAVY, ls="--", label="<<include>>", fontsize=7.2, ly=0.79)
    arrow(ax, 0.61, 0.63, 0.50, 0.70, color=CRIMSON, ls="--", label="<<extend>>", fontsize=7.2, ly=0.65)
    arrow(ax, 0.50, 0.52, 0.61, 0.47, color=NAVY, ls="--", label="<<include>>", fontsize=7.2, ly=0.52)
    arrow(ax, 0.50, 0.33, 0.61, 0.31, color=AMBER, ls="--", label="<<include>>", fontsize=7.2, ly=0.355)
    arrow(ax, 0.50, 0.28, 0.61, 0.16, color=NAVY, ls="--", label="<<include>>", fontsize=7.2, lx=0.56, ly=0.20)

    save_fig(fig, "fig_3_2_usecase_analysis.png")


# ==============================================================================
# 6. DOMAIN MODEL (Chapter 4)
# ==============================================================================
def make_fig_4_1_domain_model():
    fig, ax = plt.subplots(figsize=(11.0, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "PlantGuard AI — Object-Oriented Domain Model",
            ha="center", va="top", fontsize=13.5, fontweight="bold", color=DARK_GREEN)

    def entity_box(x, y, w, h, title, attrs, hc=DARK_GREEN, bg=WHITE):
        box(ax, x, y + h - 0.048, w, 0.048, title, fc=hc, ec=hc, tc=WHITE, fontsize=8.0, bold=True, radius=0.006)
        box(ax, x, y, w, h - 0.048, "\n".join(attrs), fc=bg, ec=hc, tc=SLATE_DARK, fontsize=7.1,
            ha="left", va="top", radius=0.006)

    entity_box(0.03, 0.68, 0.20, 0.19, "UserSession", ["sessionContext", "browserAgent", "activeRoute", "scanCount"], NAVY)
    entity_box(0.30, 0.68, 0.21, 0.19, "LeafImageInput", ["filename: str", "mimeType: str", "fileSizeBytes: int", "exifOrientation: int"], DARK_GREEN)
    entity_box(0.58, 0.68, 0.20, 0.19, "PreprocessingStage", ["exifTransposed: bool", "targetSize: (224,224)", "colorMode: RGB", "tensorShape: (1,3,224,224)"], "#0F766E")
    entity_box(0.81, 0.68, 0.17, 0.19, "ClassTaxonomy", ["numClasses: 71", "cropSpecies: 20", "unknownIdx: 57", "sha256Hash"], PURPLE)

    entity_box(0.30, 0.36, 0.22, 0.20, "PlantDiseaseClassifier", ["architecture: EffNet-B0", "weightsPath: .pth", "device: cpu/cuda", "strictLoaded: bool"], AMBER)
    entity_box(0.59, 0.36, 0.22, 0.20, "DiseasePrediction", ["crop: str", "disease: str", "status: Healthy/Infected", "confidencePct: float"], DARK_GREEN)
    entity_box(0.83, 0.36, 0.15, 0.20, "TopKRanking", ["rank: 1..3", "crop: str", "disease: str", "confidence: float"], MED_GREEN)

    entity_box(0.03, 0.08, 0.22, 0.19, "ContactInquiry", ["senderName: str", "senderEmail: str", "message: str", "dispatchedAt: str"], NAVY)
    entity_box(0.31, 0.08, 0.24, 0.19, "ScanHistoryRecord", ["id: int (in-memory)", "imagePath: str", "crop & disease", "createdAt: str"], SLATE_MED)
    entity_box(0.61, 0.08, 0.25, 0.19, "TreatmentAdvisory", ["healthStatus: str", "guidanceText: str", "interventionType", "cropSpecificNote"], "#0F766E")

    # Associations
    arrow(ax, 0.23, 0.77, 0.30, 0.77, label="submits 1..*", ly=0.80, fontsize=7)
    arrow(ax, 0.51, 0.77, 0.58, 0.77, label="1 -> 1", ly=0.80, fontsize=7)
    arrow(ax, 0.65, 0.68, 0.43, 0.56, label="feeds tensor", lx=0.52, ly=0.635, fontsize=7)
    ax.plot([0.89, 0.89, 0.48], [0.68, 0.615, 0.615], color=PURPLE, lw=1.4, zorder=4)
    arrow(ax, 0.48, 0.615, 0.48, 0.565, color=PURPLE, label="maps 71 labels", lx=0.74, ly=0.632, fontsize=7)
    arrow(ax, 0.52, 0.46, 0.59, 0.46, label="generates", ly=0.495, fontsize=7)
    arrow(ax, 0.81, 0.46, 0.83, 0.46, label="1..3", ly=0.495, fontsize=7)
    arrow(ax, 0.66, 0.36, 0.46, 0.27, label="logged in", lx=0.54, ly=0.31, fontsize=7)
    arrow(ax, 0.73, 0.36, 0.73, 0.27, label="1 -> 1", lx=0.77, ly=0.315, fontsize=7)
    arrow(ax, 0.13, 0.68, 0.13, 0.27, label="dispatches 0..*", lx=0.14, ly=0.47, fontsize=7)

    save_fig(fig, "fig_4_1_domain_model.png")


# ==============================================================================
# 7-10. SSD & SEQUENCE DIAGRAMS (Chapter 4)
# ==============================================================================
def draw_sequence(filename, title, lifelines, messages, note=None, figsize=(10.5, 6.2)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, title, ha="center", va="top", fontsize=12.5, fontweight="bold", color=DARK_GREEN)

    n = len(lifelines)
    xs = np.linspace(0.10, 0.90, n)
    top_y = 0.84
    bot_y = 0.08

    for x, (name, color) in zip(xs, lifelines):
        box(ax, x - 0.085, top_y, 0.17, 0.075, name, fc=color, ec=color, tc=WHITE, fontsize=7.8, bold=True, radius=0.01)
        ax.plot([x, x], [top_y, bot_y], linestyle="--", color=SLATE_BORDER, lw=1.3, zorder=1)

    step = (top_y - bot_y - 0.06) / max(1, len(messages))
    for i, m in enumerate(messages):
        y = top_y - 0.055 - i * step
        src, dst, label, is_ret = m
        x1, x2 = xs[src], xs[dst]
        if src == dst:
            # Self-call loop
            loop_w = 0.055
            ax.plot([x1, x1 + loop_w, x1 + loop_w], [y, y, y - step * 0.42], color=DARK_GREEN, lw=1.4, zorder=4)
            arrow(ax, x1 + loop_w, y - step * 0.42, x1 + 0.004, y - step * 0.42, color=DARK_GREEN, lw=1.4)
            ax.text(x1 + loop_w + 0.008, y - step * 0.21, label, ha="left", va="center", fontsize=7.5,
                    color=SLATE_DARK, bbox=dict(boxstyle="round,pad=0.12", fc=PALE_GREEN, ec=MED_GREEN, lw=0.6), zorder=5)
        else:
            ls = "--" if is_ret else "-"
            col = NAVY if is_ret else DARK_GREEN
            arrow(ax, x1, y, x2, y, color=col, lw=1.5, ls=ls)
            ax.text((x1 + x2) / 2, y + 0.016, label, ha="center", va="bottom", fontsize=7.5,
                    color=col, fontweight="bold" if not is_ret else "normal",
                    bbox=dict(boxstyle="round,pad=0.1", fc=WHITE, ec="none", alpha=0.92), zorder=5)

    if note:
        box(ax, 0.08, 0.015, 0.84, 0.052, note, fc=LIGHT_AMBER, ec=AMBER, lw=1.0, fontsize=7.5, tc=SLATE_DARK)
    save_fig(fig, filename)


def make_sequence_diagrams():
    # Fig 4.2 SSD: Leaf Disease Diagnosis
    draw_sequence(
        "fig_4_2_ssd_diagnosis.png",
        "System Sequence Diagram (SSD) — Multi-Crop Leaf Disease Diagnosis",
        [("Farmer / User", NAVY), ("PlantGuard AI\nWeb System", DARK_GREEN)],
        [
            (0, 1, "1. openWorkspace()", False),
            (1, 0, "renderWorkspace(dropZone, metrics)", True),
            (0, 1, "2. selectLeafImage(file: JPG/PNG/WEBP <=16MB)", False),
            (1, 0, "displayLocalPreview(dataURL)", True),
            (0, 1, "3. submitAnalysis(POST /api/predict)", False),
            (1, 1, "4. validate + EXIF + Resize(224x224) + EffNet-B0", False),
            (1, 0, "5. returnDiagnosis(crop, disease, status, conf%, top3, treatment)", True),
            (0, 1, "6. resetForNewScan()", False),
        ],
        note="Black-box view: Internal preprocessing, tensor inference, and balanced label parsing occur inside PlantGuard AI."
    )

    # Fig 4.3 SSD: History & Contact
    draw_sequence(
        "fig_4_3_ssd_history_contact.png",
        "System Sequence Diagram (SSD) — Session Telemetry, History & Contact Dispatch",
        [("Farmer / User", NAVY), ("PlantGuard AI\nWeb System", DARK_GREEN), ("SMTP Mail\nServer", AMBER)],
        [
            (0, 1, "1. requestDashboardStats(GET /api/stats)", False),
            (1, 0, "returnStats(total_scans, healthy_scans, infected_scans)", True),
            (0, 1, "2. requestScanHistory(GET /api/history)", False),
            (1, 0, "returnInMemoryRecords(scan_history[])", True),
            (0, 1, "3. submitContactInquiry(POST /api/contact: name, email, msg)", False),
            (1, 2, "4. dispatchEmailNotification(recipients[3])", False),
            (2, 1, "smtpAck / devSimulationLog", True),
            (1, 0, "5. returnConfirmation(success: true)", True),
        ],
        note="Note: scan_history resides in server memory (resets on restart); /api/contact uses SMTP or dev simulation mode."
    )

    # Fig 4.4 Detailed Sequence: POST /api/predict
    draw_sequence(
        "fig_4_4_seq_inference.png",
        "Sequence Diagram — End-to-End Leaf Diagnosis Pipeline (POST /api/predict)",
        [("Browser UI\n(script.js)", NAVY), ("Flask API\n(app.py)", DARK_GREEN),
         ("PlantDiseaseEngine\n(model_engine.py)", "#0F766E"), ("EfficientNet-B0\n(PyTorch)", AMBER)],
        [
            (0, 1, "1. POST /api/predict (FormData: file)", False),
            (1, 1, "2. allowed_file() + secure_filename() + save()", False),
            (1, 2, "3. analyze_leaf(filepath)", False),
            (2, 2, "4. load_model() [lazy singleton, strict=True]", False),
            (2, 2, "5. preprocess_image(): EXIF -> RGB -> Resize(224,224) -> Norm", False),
            (2, 3, "6. forward(tensor[1,3,224,224]) under torch.no_grad()", False),
            (3, 2, "7. logits[1, 71]", True),
            (2, 2, "8. softmax() -> topk(3) -> _parse_class_name() -> treatment", False),
            (2, 1, "9. result dict (crop, disease, status, conf, top_predictions)", True),
            (1, 0, "10. HTTP 200 JSON + append scan_history[0]", True),
        ],
        figsize=(11.2, 6.8)
    )

    # Fig 4.5 Sequence: Error & Unknown Disease Handling
    draw_sequence(
        "fig_4_5_seq_error_unknown.png",
        "Sequence Diagram — Invalid File Rejection & Closed-Set Unknown Disease Handling",
        [("Browser UI\n(script.js)", NAVY), ("Flask API\n(app.py)", DARK_GREEN),
         ("PlantDiseaseEngine\n(model_engine.py)", "#0F766E")],
        [
            (0, 1, "1. POST /api/predict (invalid ext .pdf or corrupted bytes)", False),
            (1, 0, "2a. [Unsupported ext] HTTP 400 JSON error + Toast alert", True),
            (1, 2, "2b. [Valid ext, corrupt bytes] analyze_leaf(filepath)", False),
            (2, 1, "raise ValueError('Unable to decode image file')", True),
            (1, 0, "3. HTTP 400 JSON ('Image analysis failed') — zero crash", True),
            (0, 1, "4. POST /api/predict (unsupported crop / unseen leaf)", False),
            (1, 2, "5. analyze_leaf() -> argmax hits class idx 57 ('Unknown Disease')", False),
            (2, 1, "6. {crop:'Unknown', disease:'Unknown Disease', status:'Infected'}", True),
            (1, 0, "7. HTTP 200 JSON -> Display Unknown Warning & Top-3", True),
        ],
        note="Honest Design Note: No secondary softmax cutoff overrides index 57; Unknown Disease is predicted directly by the 71-way head."
    )


# ==============================================================================
# 11. COLLABORATION DIAGRAM (Chapter 4)
# ==============================================================================
def make_fig_4_6_collaboration():
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "UML Collaboration Diagram — PlantGuard AI Diagnostic Subsystem",
            ha="center", va="top", fontsize=13, fontweight="bold", color=DARK_GREEN)

    box(ax, 0.03, 0.45, 0.15, 0.13, ":Farmer\n(Actor)", fc=LIGHT_BLUE, ec=NAVY, lw=1.6, bold=True)
    box(ax, 0.26, 0.45, 0.17, 0.13, ":WorkspaceUI\n(script.js)", fc=PALE_GREEN, ec=DARK_GREEN, lw=1.6, bold=True)
    box(ax, 0.51, 0.45, 0.18, 0.13, ":FlaskController\n(app.py)", fc=DARK_GREEN, ec=DARK_GREEN, tc=WHITE, lw=1.6, bold=True)
    box(ax, 0.78, 0.72, 0.19, 0.13, ":PreprocessUnit\n(PIL/Torchvision)", fc=LIGHT_BLUE, ec="#0F766E", lw=1.5, bold=True)
    box(ax, 0.78, 0.45, 0.19, 0.13, ":PlantDiseaseEngine\n(EfficientNet-B0)", fc=LIGHT_AMBER, ec=AMBER, lw=1.6, bold=True)
    box(ax, 0.78, 0.16, 0.19, 0.13, ":ClassTaxonomy\n(class_names.json)", fc=LIGHT_PURPLE, ec=PURPLE, lw=1.5, bold=True)
    box(ax, 0.49, 0.16, 0.22, 0.13, ":ScanHistoryStore\n(In-Memory List)", fc=SLATE_LIGHT, ec=SLATE_MED, lw=1.5, bold=True)

    arrow(ax, 0.18, 0.54, 0.26, 0.54, label="1: uploadLeaf()", ly=0.58, fontsize=7.5)
    arrow(ax, 0.26, 0.48, 0.18, 0.48, ls="--", color=NAVY, label="9: renderResult()", ly=0.43, fontsize=7.5)
    arrow(ax, 0.43, 0.54, 0.51, 0.54, label="2: POST /api/predict", ly=0.58, fontsize=7.5)
    arrow(ax, 0.51, 0.48, 0.43, 0.48, ls="--", color=NAVY, label="8: JSON Response", ly=0.43, fontsize=7.5)
    arrow(ax, 0.69, 0.53, 0.78, 0.53, label="3: analyze_leaf()", ly=0.57, fontsize=7.5)
    arrow(ax, 0.87, 0.58, 0.87, 0.72, label="4: EXIF+Resize(224)", lx=0.80, ly=0.65, fontsize=7.2)
    arrow(ax, 0.87, 0.45, 0.87, 0.29, label="5: parseLabel(71)", lx=0.80, ly=0.37, fontsize=7.2)
    arrow(ax, 0.78, 0.49, 0.69, 0.49, ls="--", color=NAVY, label="6: top3+treatment", ly=0.43, fontsize=7.2)
    arrow(ax, 0.60, 0.45, 0.60, 0.29, label="7: insertRecord()", lx=0.52, ly=0.37, fontsize=7.5)

    save_fig(fig, "fig_4_6_collaboration.png")


# ==============================================================================
# 12. DESIGN CLASS DIAGRAM (Chapter 4)
# ==============================================================================
def make_fig_4_7_class_diagram():
    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.978, "PlantGuard AI — Three-Layer Design Class Diagram",
            ha="center", va="top", fontsize=13.5, fontweight="bold", color=DARK_GREEN)

    # Layer swimlanes
    lanes = [
        (0.70, 0.24, "Presentation Layer (HTML5 / CSS3 / Vanilla JS)", "#EFF6FF", NAVY),
        (0.36, 0.30, "Domain / Application Layer (Flask Backend & PyTorch Engine)", PALE_GREEN, DARK_GREEN),
        (0.03, 0.29, "Data & Asset Layer (File-Based Models & In-Memory State)", SLATE_LIGHT, SLATE_MED),
    ]
    for ly, lh, ltitle, lbg, lec in lanes:
        p = FancyBboxPatch((0.02, ly), 0.96, lh, boxstyle="round,pad=0.005,rounding_size=0.015",
                           fc=lbg, ec=lec, lw=1.4, zorder=1)
        ax.add_patch(p)
        ax.text(0.035, ly + lh - 0.008, ltitle, ha="left", va="top", fontsize=8.6, fontweight="bold", color=lec)

    def uml_class(x, y, w, h, name, attrs, methods, hc):
        hh = 0.036
        ah = (h - hh) * 0.44
        mh = (h - hh) * 0.56
        for ry, rh, fc, tc, txt, bold, ha, va in [
            (y + h - hh, hh, hc, WHITE, name, True, "center", "center"),
            (y + mh, ah, WHITE, SLATE_DARK, "\n".join(attrs), False, "left", "center"),
            (y, mh, WHITE, SLATE_DARK, "\n".join(methods), False, "left", "center"),
        ]:
            p = FancyBboxPatch((x, ry), w, rh, boxstyle="round,pad=0.001,rounding_size=0.004",
                               fc=fc, ec=hc, lw=1.1, zorder=3)
            ax.add_patch(p)
            tx = x + w / 2 if ha == "center" else x + 0.01
            ax.text(tx, ry + rh / 2, txt, ha=ha, va=va, fontsize=7.6 if bold else 6.6,
                    color=tc, fontweight="bold" if bold else "normal", zorder=4, linespacing=1.22)

    # Presentation
    uml_class(0.04, 0.715, 0.28, 0.185, "WorkspaceUI (script.js)",
              ["- selectedFile: File", "- API_BASE: string"],
              ["+ handleSelectedFile(file)", "+ runAnalysis(file)", "+ displayResults(res)"], NAVY)
    uml_class(0.36, 0.715, 0.28, 0.185, "NavigationController",
              ["- activeRoute: string", "- simStageIndex: int"],
              ["+ initNavigation()", "+ initScrollSpy()", "+ initProcedureSimulator()"], NAVY)
    uml_class(0.68, 0.715, 0.28, 0.185, "ContactAndStatsUI",
              ["- contactForm: HTMLElement"],
              ["+ initContactForm()", "+ loadDashboardStats()", "+ showToast(msg, type)"], NAVY)

    # Domain
    uml_class(0.04, 0.378, 0.29, 0.242, "FlaskAppController (app.py)",
              ["+ ALLOWED_EXTENSIONS: set", "+ MAX_CONTENT_LENGTH: 16MB", "+ scan_history: list"],
              ["+ predict() [POST /api/predict]", "+ allowed_file(name, obj)", "+ get_stats() / get_history()", "+ delete_history_record(id)"], DARK_GREEN)
    uml_class(0.36, 0.378, 0.32, 0.242, "PlantDiseaseEngine",
              ["- _model: EfficientNet", "- _class_names: list[71]", "- _device: torch.device"],
              ["+ load_model() [strict=True]", "+ preprocess_image(path)", "+ _parse_class_name(lbl)", "+ analyze_leaf(path) -> dict"], DARK_GREEN)
    uml_class(0.71, 0.378, 0.25, 0.242, "EmailDispatcher",
              ["- SMTP_SERVER: str", "- SMTP_PORT: int", "- RECIPIENT_EMAILS: list"],
              ["+ handle_contact()", "+ dispatch_feedback_email()"], "#0F766E")

    # Data
    uml_class(0.04, 0.048, 0.28, 0.228, "TempUploadStore",
              ["+ UPLOAD_FOLDER: path", "+ secureFilename: str"],
              ["+ save(filepath)", "+ serve_uploaded_file()"], SLATE_MED)
    uml_class(0.36, 0.048, 0.30, 0.228, "ModelCheckpointStore",
              ["+ MODEL_PATH: .pth (16.7MB)", "+ CLASS_NAMES_PATH: .json", "+ SHA256: 0fe527...8d00"],
              ["+ torch.load(weights_only=True)", "+ json.load(71 labels)"], AMBER)
    uml_class(0.70, 0.048, 0.26, 0.228, "InMemoryScanHistory",
              ["+ next_id: int", "+ records: list[dict]"],
              ["+ insert(0, record)", "+ clear() / filter_by_id()"], PURPLE)

    # Connectors
    arrow(ax, 0.18, 0.715, 0.18, 0.622, color=NAVY, label="HTTP POST", lx=0.23, ly=0.675, fontsize=6.8)
    arrow(ax, 0.82, 0.715, 0.82, 0.622, color=NAVY, label="JSON API", lx=0.87, ly=0.675, fontsize=6.8)
    arrow(ax, 0.33, 0.50, 0.36, 0.50, color=DARK_GREEN)
    arrow(ax, 0.18, 0.378, 0.18, 0.278, color=SLATE_MED, ls="--")
    arrow(ax, 0.52, 0.378, 0.52, 0.278, color=AMBER, ls="--", label="reads", lx=0.555, ly=0.332, fontsize=6.8)
    ax.plot([0.28, 0.28, 0.83], [0.378, 0.338, 0.338], color=PURPLE, ls="--", lw=1.3, zorder=4)
    arrow(ax, 0.83, 0.338, 0.83, 0.278, color=PURPLE, ls="--", label="logs", lx=0.86, ly=0.312, fontsize=6.8)

    save_fig(fig, "fig_4_7_class_diagram.png")


# ==============================================================================
# 13 & 14. STATE TRANSITION DIAGRAMS (Chapter 4)
# ==============================================================================
def make_fig_4_8_state_session():
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "State Transition Diagram — Leaf Analysis Session Lifecycle",
            ha="center", va="top", fontsize=13, fontweight="bold", color=DARK_GREEN)

    # Initial node
    ax.add_patch(patches.Circle((0.05, 0.66), 0.018, fc=SLATE_DARK, ec=SLATE_DARK, zorder=4))
    box(ax, 0.11, 0.58, 0.13, 0.15, "IDLE\n(Waiting for\nLeaf Upload)", fc=SLATE_LIGHT, ec=SLATE_DARK, bold=True, fontsize=8)
    box(ax, 0.30, 0.58, 0.15, 0.15, "IMAGE_SELECTED\n(Local Preview\nRendered)", fc=LIGHT_BLUE, ec=NAVY, bold=True, fontsize=7.8)
    box(ax, 0.52, 0.58, 0.17, 0.15, "VALIDATING &\nPREPROCESSING\n(EXIF + 224x224)", fc=LIGHT_AMBER, ec=AMBER, bold=True, fontsize=7.6)
    box(ax, 0.76, 0.58, 0.18, 0.15, "INFERRING\n(EfficientNet-B0\n71-Class Softmax)", fc=PALE_GREEN, ec=DARK_GREEN, bold=True, fontsize=7.6)
    box(ax, 0.66, 0.18, 0.24, 0.16, "RESULT_DISPLAYED\n(Crop, Disease, Status,\nConf%, Top-3, Treatment)", fc=LIGHT_GREEN, ec=DARK_GREEN, lw=1.8, bold=True, fontsize=7.6)
    box(ax, 0.28, 0.18, 0.22, 0.16, "ERROR\n(HTTP 400/500 Toast;\nUnsupported/Corrupt)", fc=LIGHT_RED, ec=CRIMSON, lw=1.6, bold=True, fontsize=7.6)

    arrow(ax, 0.068, 0.66, 0.11, 0.66)
    arrow(ax, 0.24, 0.66, 0.30, 0.66, label="drop/browse", ly=0.71, fontsize=7.2)
    arrow(ax, 0.45, 0.66, 0.52, 0.66, label="click Analyze", ly=0.71, fontsize=7.2)
    arrow(ax, 0.69, 0.66, 0.76, 0.66, label="valid RGB", ly=0.71, fontsize=7.2)
    arrow(ax, 0.85, 0.58, 0.80, 0.34, label="JSON 200 OK", lx=0.89, ly=0.46, fontsize=7.2)
    arrow(ax, 0.60, 0.58, 0.42, 0.34, color=CRIMSON, label="invalid/corrupt", lx=0.56, ly=0.46, fontsize=7.2)
    arrow(ax, 0.38, 0.58, 0.38, 0.34, color=CRIMSON, label="bad MIME/>16MB", lx=0.31, ly=0.46, fontsize=7.0)
    arrow(ax, 0.28, 0.26, 0.17, 0.58, color=NAVY, label="retry/change", lx=0.17, ly=0.38, fontsize=7.2)
    arrow(ax, 0.66, 0.22, 0.14, 0.58, color=DARK_GREEN, rad=-0.22, label="click Perform New Scan", lx=0.42, ly=0.07, fontsize=7.5)

    save_fig(fig, "fig_4_8_state_session.png")


def make_fig_4_9_state_engine():
    fig, ax = plt.subplots(figsize=(10.2, 4.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "State Transition Diagram — PlantDiseaseEngine Lifecycle (model_engine.py)",
            ha="center", va="top", fontsize=12.5, fontweight="bold", color=DARK_GREEN)

    ax.add_patch(patches.Circle((0.05, 0.64), 0.018, fc=SLATE_DARK, ec=SLATE_DARK, zorder=4))
    box(ax, 0.11, 0.56, 0.15, 0.16, "UNLOADED\n(_model = None,\n_class_names = [])", fc=SLATE_LIGHT, ec=SLATE_DARK, bold=True, fontsize=7.8)
    box(ax, 0.33, 0.56, 0.20, 0.16, "LOADING_MODEL\n(class_names.json +\ntorch.load strict=True)", fc=LIGHT_AMBER, ec=AMBER, bold=True, fontsize=7.6)
    box(ax, 0.60, 0.56, 0.16, 0.16, "READY\n(model.eval(),\nCached Singleton)", fc=LIGHT_GREEN, ec=DARK_GREEN, lw=1.8, bold=True, fontsize=7.8)
    box(ax, 0.82, 0.56, 0.15, 0.16, "INFERRING\n(torch.no_grad()\nSoftmax Top-3)", fc=LIGHT_BLUE, ec=NAVY, bold=True, fontsize=7.6)
    box(ax, 0.33, 0.15, 0.27, 0.17, "FALLBACK_MD5\n(Only if TORCH_AVAILABLE=False\nor weight load fails — inactive locally)", fc=LIGHT_RED, ec=CRIMSON, bold=True, fontsize=7.3)

    arrow(ax, 0.068, 0.64, 0.11, 0.64)
    arrow(ax, 0.26, 0.64, 0.33, 0.64, label="first analyze_leaf()", ly=0.70, fontsize=7.2)
    arrow(ax, 0.53, 0.64, 0.60, 0.64, label="360/360 keys OK", ly=0.70, fontsize=7.2)
    arrow(ax, 0.76, 0.68, 0.82, 0.68, label="tensor", ly=0.73, fontsize=7.2)
    arrow(ax, 0.82, 0.60, 0.76, 0.60, ls="--", color=NAVY, label="result", ly=0.53, fontsize=7.2)
    arrow(ax, 0.43, 0.56, 0.43, 0.32, color=CRIMSON, label="load exception / no torch", lx=0.53, ly=0.44, fontsize=7.2)

    save_fig(fig, "fig_4_9_state_engine.png")


# ==============================================================================
# 15-18. CHAPTER 5 STRUCTURED DIAGRAMS (ERD, Context, L1, L2 DFD)
# ==============================================================================
def make_fig_5_1_erd():
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Conceptual Entity-Relationship Diagram (ERD) — PlantGuard AI",
            ha="center", va="top", fontsize=13, fontweight="bold", color=DARK_GREEN)
    ax.text(0.5, 0.91, "Note: Current Flask runtime uses stateless in-memory scan_history; normalized schema shown for optional future RDBMS persistence",
            ha="center", va="top", fontsize=8.3, color=SLATE_MED, style="italic")

    def tbl(x, y, w, h, name, rows, hc):
        box(ax, x, y + h - 0.048, w, 0.048, name, fc=hc, ec=hc, tc=WHITE, fontsize=8.2, bold=True, radius=0.006)
        box(ax, x, y, w, h - 0.048, "\n".join(rows), fc=WHITE, ec=hc, tc=SLATE_DARK, fontsize=7.2, ha="left", va="top", radius=0.006)

    tbl(0.03, 0.55, 0.22, 0.27, "USER_SESSION", ["PK  session_id : UUID", "     client_ip : VARCHAR", "     started_at : TIMESTAMP", "     scan_count : INT"], NAVY)
    tbl(0.35, 0.55, 0.24, 0.27, "LEAF_UPLOAD", ["PK  upload_id : INT", "FK  session_id : UUID", "     filename : VARCHAR", "     image_path : VARCHAR", "     uploaded_at : TIMESTAMP"], DARK_GREEN)
    tbl(0.70, 0.55, 0.27, 0.27, "DIAGNOSIS_RESULT", ["PK  result_id : INT", "FK  upload_id : INT", "FK  model_id : INT", "     crop / disease / status", "     confidence : FLOAT", "     top3_json : TEXT"], "#0F766E")
    tbl(0.70, 0.14, 0.27, 0.27, "MODEL_REGISTRY", ["PK  model_id : INT", "     arch : EfficientNet-B0", "     weights_sha256 : CHAR(64)", "     num_classes : 71", "     test_macro_f1 : 0.9696"], AMBER)
    tbl(0.03, 0.14, 0.27, 0.27, "CONTACT_INQUIRY", ["PK  inquiry_id : INT", "FK  session_id : UUID", "     sender_name : VARCHAR", "     sender_email : VARCHAR", "     message : TEXT", "     dispatched_at : TIMESTAMP"], PURPLE)

    arrow(ax, 0.25, 0.68, 0.35, 0.68, style="-", color=SLATE_DARK, label="1 : 0..*", ly=0.72, fontsize=8)
    arrow(ax, 0.59, 0.68, 0.70, 0.68, style="-", color=SLATE_DARK, label="1 : 1", ly=0.72, fontsize=8)
    arrow(ax, 0.835, 0.41, 0.835, 0.55, style="-", color=AMBER, label="1 : 0..*", lx=0.89, ly=0.48, fontsize=8)
    arrow(ax, 0.14, 0.55, 0.14, 0.41, style="-", color=PURPLE, label="1 : 0..*", lx=0.195, ly=0.48, fontsize=8)

    save_fig(fig, "fig_5_1_erd.png")


def make_fig_5_2_dfd_context():
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "Context-Level Data Flow Diagram (Level 0 DFD) — PlantGuard AI",
            ha="center", va="top", fontsize=13, fontweight="bold", color=DARK_GREEN)

    # External Entities
    box(ax, 0.04, 0.42, 0.19, 0.18, "Farmer /\nAgronomist\n(External Entity)", fc=LIGHT_BLUE, ec=NAVY, lw=1.8, bold=True, fontsize=8.8)
    box(ax, 0.77, 0.64, 0.19, 0.16, "Curated Dataset\n& Model Weights\n(Offline Training)", fc=LIGHT_AMBER, ec=AMBER, lw=1.6, bold=True, fontsize=8.2)
    box(ax, 0.77, 0.20, 0.19, 0.16, "SMTP Email\nServer / Team\n(External Service)", fc=LIGHT_PURPLE, ec=PURPLE, lw=1.6, bold=True, fontsize=8.2)

    # Central Process 0
    circ = patches.Circle((0.50, 0.51), 0.155, fc=PALE_GREEN, ec=DARK_GREEN, lw=2.4, zorder=3)
    ax.add_patch(circ)
    ax.text(0.50, 0.51, "Process 0\n\nPlantGuard AI\nDisease Detection\nSystem\n(71 Classes)", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=DARK_GREEN, zorder=4)

    arrow(ax, 0.23, 0.55, 0.35, 0.55, label="Leaf Image Upload &\nContact Form", ly=0.63, fontsize=7.8)
    arrow(ax, 0.35, 0.47, 0.23, 0.47, color=NAVY, label="Crop, Disease, Status,\nConf%, Top-3, Treatment", ly=0.37, fontsize=7.8)
    arrow(ax, 0.77, 0.71, 0.64, 0.60, color=AMBER, label="Trained .pth &\nclass_names.json", lx=0.73, ly=0.56, fontsize=7.5)
    arrow(ax, 0.64, 0.42, 0.77, 0.30, color=PURPLE, label="Formatted HTML/Text\nInquiry Email", lx=0.73, ly=0.41, fontsize=7.5)

    save_fig(fig, "fig_5_2_dfd_context.png")


def make_fig_5_3_dfd_level1():
    fig, ax = plt.subplots(figsize=(11.2, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Level 1 Data Flow Diagram (DFD) — PlantGuard AI",
            ha="center", va="top", fontsize=13.5, fontweight="bold", color=DARK_GREEN)

    # External entities
    box(ax, 0.02, 0.44, 0.13, 0.16, "Farmer /\nEnd User", fc=LIGHT_BLUE, ec=NAVY, lw=1.7, bold=True, fontsize=8.5)
    box(ax, 0.85, 0.08, 0.13, 0.13, "SMTP Mail\nServer", fc=LIGHT_PURPLE, ec=PURPLE, lw=1.5, bold=True, fontsize=8.0)

    # Processes
    box(ax, 0.22, 0.72, 0.17, 0.14, "1.0\nIngest & Validate\nLeaf Upload", fc=PALE_GREEN, ec=DARK_GREEN, lw=1.6, bold=True, fontsize=8.0)
    box(ax, 0.46, 0.72, 0.18, 0.14, "2.0\nEXIF, RGB &\nResize(224x224)", fc=PALE_GREEN, ec=DARK_GREEN, lw=1.6, bold=True, fontsize=8.0)
    box(ax, 0.72, 0.72, 0.22, 0.14, "3.0\nEfficientNet-B0\n71-Class Inference", fc=PALE_GREEN, ec=DARK_GREEN, lw=1.6, bold=True, fontsize=8.0)
    box(ax, 0.46, 0.38, 0.21, 0.14, "4.0\nParse Label, Top-3 &\nTreatment Advisory", fc=PALE_GREEN, ec=DARK_GREEN, lw=1.6, bold=True, fontsize=8.0)
    box(ax, 0.22, 0.08, 0.20, 0.14, "5.0\nSession History &\nContact Dispatch", fc=PALE_GREEN, ec=DARK_GREEN, lw=1.6, bold=True, fontsize=8.0)

    # Data Stores (open right border style via box)
    box(ax, 0.22, 0.44, 0.17, 0.10, "D1 | Temp Uploads\n(uploads/)", fc=LIGHT_AMBER, ec=AMBER, lw=1.4, fontsize=7.6, bold=True, radius=0.003)
    box(ax, 0.72, 0.44, 0.22, 0.10, "D2 | Model & Taxonomy\n(.pth + class_names.json)", fc=LIGHT_AMBER, ec=AMBER, lw=1.4, fontsize=7.4, bold=True, radius=0.003)
    box(ax, 0.50, 0.09, 0.22, 0.10, "D3 | In-Memory History\n(scan_history[])", fc=LIGHT_AMBER, ec=AMBER, lw=1.4, fontsize=7.6, bold=True, radius=0.003)

    arrow(ax, 0.15, 0.56, 0.22, 0.76, label="Leaf File", lx=0.16, ly=0.69, fontsize=7.2)
    arrow(ax, 0.30, 0.72, 0.30, 0.54, label="Save", lx=0.27, ly=0.63, fontsize=7.0)
    arrow(ax, 0.39, 0.79, 0.46, 0.79, label="Valid Path", ly=0.83, fontsize=7.0)
    arrow(ax, 0.64, 0.79, 0.72, 0.79, label="Tensor", ly=0.83, fontsize=7.0)
    arrow(ax, 0.83, 0.54, 0.83, 0.72, color=AMBER, label="Weights", lx=0.88, ly=0.63, fontsize=7.0)
    arrow(ax, 0.78, 0.72, 0.60, 0.52, label="Softmax Probs", lx=0.67, ly=0.63, fontsize=7.0)
    arrow(ax, 0.72, 0.47, 0.67, 0.47, color=AMBER)
    arrow(ax, 0.46, 0.40, 0.15, 0.46, color=NAVY, rad=-0.22, label="JSON Diagnosis", lx=0.30, ly=0.33, fontsize=7.3)
    arrow(ax, 0.56, 0.38, 0.60, 0.19, label="Log Scan", lx=0.63, ly=0.29, fontsize=7.0)
    arrow(ax, 0.12, 0.44, 0.24, 0.22, label="History/Contact", lx=0.14, ly=0.29, fontsize=7.0)
    arrow(ax, 0.42, 0.15, 0.50, 0.15, label="Read/Del", ly=0.19, fontsize=7.0)
    ax.plot([0.32, 0.32, 0.91], [0.08, 0.025, 0.025], color=PURPLE, lw=1.4, zorder=4)
    arrow(ax, 0.91, 0.025, 0.91, 0.08, color=PURPLE, label="SMTP Email Dispatch", lx=0.62, ly=0.025, fontsize=7.2)

    save_fig(fig, "fig_5_3_dfd_level1.png")


def make_fig_5_4_dfd_level2():
    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "Level 2 Data Flow Diagram — Decomposition of Processes 2.0 & 3.0 (AI Pipeline)",
            ha="center", va="top", fontsize=12.8, fontweight="bold", color=DARK_GREEN)

    # Outer grouping boxes
    ax.add_patch(FancyBboxPatch((0.03, 0.18), 0.44, 0.66, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc="#F0FDFA", ec="#0F766E", lw=1.5, ls="--", zorder=1))
    ax.text(0.25, 0.82, "Process 2.0: Preprocessing Engine", ha="center", va="top", fontsize=9.2, fontweight="bold", color="#0F766E")

    ax.add_patch(FancyBboxPatch((0.52, 0.18), 0.45, 0.66, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=PALE_GREEN, ec=DARK_GREEN, lw=1.5, ls="--", zorder=1))
    ax.text(0.745, 0.82, "Process 3.0: Neural Inference & Parsing", ha="center", va="top", fontsize=9.2, fontweight="bold", color=DARK_GREEN)

    box(ax, 0.06, 0.56, 0.17, 0.16, "2.1\nPIL Decode &\nEXIF Transpose", fc=WHITE, ec="#0F766E", bold=True, fontsize=7.8)
    box(ax, 0.27, 0.56, 0.17, 0.16, "2.2\nRGB Convert &\nResize(224,224)", fc=WHITE, ec="#0F766E", bold=True, fontsize=7.8)
    box(ax, 0.16, 0.25, 0.24, 0.16, "2.3\nToTensor() & ImageNet\nMean/Std Normalization", fc=WHITE, ec="#0F766E", bold=True, fontsize=7.8)

    box(ax, 0.55, 0.56, 0.18, 0.16, "3.1\nEfficientNet-B0\nForward Pass", fc=WHITE, ec=DARK_GREEN, bold=True, fontsize=7.8)
    box(ax, 0.77, 0.56, 0.17, 0.16, "3.2\nSoftmax & Top-3\nProbability Rank", fc=WHITE, ec=DARK_GREEN, bold=True, fontsize=7.8)
    box(ax, 0.61, 0.25, 0.29, 0.16, "3.3\nBalanced-Paren Label Parser\n& Treatment Rule Mapping", fc=WHITE, ec=DARK_GREEN, bold=True, fontsize=7.8)

    arrow(ax, 0.23, 0.64, 0.27, 0.64)
    arrow(ax, 0.35, 0.56, 0.28, 0.41, label="224x224 RGB", lx=0.37, ly=0.48, fontsize=7.0)
    arrow(ax, 0.40, 0.33, 0.55, 0.62, color=DARK_GREEN, lw=1.8, label="Tensor(1,3,224,224)", lx=0.495, ly=0.49, fontsize=7.2)
    arrow(ax, 0.73, 0.64, 0.77, 0.64, label="71 logits", ly=0.69, fontsize=7.0)
    arrow(ax, 0.85, 0.56, 0.78, 0.41, label="Top-3 IDs", lx=0.87, ly=0.48, fontsize=7.0)
    box(ax, 0.18, 0.04, 0.64, 0.085, "Output to Process 4.0 -> {crop, disease, status, confidence%, treatment, top_predictions[3]}",
        fc=LIGHT_AMBER, ec=AMBER, lw=1.2, fontsize=8.0, bold=True)
    arrow(ax, 0.75, 0.25, 0.62, 0.125, color=AMBER, lw=1.6)

    save_fig(fig, "fig_5_4_dfd_level2.png")


# ==============================================================================
# 19-21. CHAPTER 6 UI DESIGN DIAGRAMS (Site Map, Storyboards, Nav Map)
# ==============================================================================
def make_fig_6_1_sitemap():
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Site Map — PlantGuard AI Web Application Structure",
            ha="center", va="top", fontsize=13.5, fontweight="bold", color=DARK_GREEN)

    box(ax, 0.36, 0.76, 0.28, 0.12, "PlantGuard AI Home (/)\nLanding Hero | Navigation Bar | Live Metrics",
        fc=DARK_GREEN, ec=DARK_GREEN, tc=WHITE, bold=True, fontsize=8.5)

    modules = [
        (0.03, "How It Works\n(/howitworks)", ["5-Stage Animated\nWorkflow Simulator", "Step-by-Step Guide"]),
        (0.20, "Diagnostic Workspace\n(/workspace)", ["Drag-Drop Upload", "Preview & Progress", "Results, Top-3 &\nTreatment Card"]),
        (0.39, "About Project\n(/about)", ["Mission & Architecture", "EfficientNet-B0 Overview", "20 Crops / 71 Classes"]),
        (0.57, "FAQ\n(/faq)", ["Supported Formats", "Accuracy & Privacy", "Usage Guidance"]),
        (0.73, "Contact & Feedback\n(/contact)", ["Inquiry Form", "POST /api/contact\n(SMTP Dispatch)"]),
        (0.87, "REST API\n(/api/*)", ["POST /api/predict", "GET /api/stats", "GET/DEL /api/history"]),
    ]

    widths = [0.15, 0.17, 0.16, 0.14, 0.13, 0.11]
    for (mx, mtitle, subs), mw in zip(modules, widths):
        box(ax, mx, 0.50, mw, 0.12, mtitle, fc=LIGHT_GREEN, ec=MED_GREEN, lw=1.5, bold=True, fontsize=7.4)
        ax.plot([0.50, mx + mw / 2], [0.76, 0.62], color=DARK_GREEN, lw=1.3, zorder=2)
        sy = 0.36
        for s in subs:
            sh = 0.095 if "\n" in s else 0.075
            box(ax, mx, sy - sh + 0.05, mw, sh, s, fc=WHITE, ec=SLATE_BORDER, lw=1.0, fontsize=6.8)
            sy -= (sh + 0.022)
        ax.plot([mx + mw / 2, mx + mw / 2], [0.50, 0.41], color=SLATE_MED, lw=1.1, zorder=2)

    save_fig(fig, "fig_6_1_sitemap.png")


def make_fig_6_2_storyboards():
    """
    Builds a crisp 6-panel UI Storyboard directly from REAL captured screenshots
    of the live running PlantGuard AI Flask application (zero dummy wireframes),
    plus two full-width high-DPI live showcase figures (fig_6_3_live_preview.png
    and fig_6_4_live_diagnosis.png).
    """
    ss_dir = os.path.join(BUILD_DIR, "screenshots")
    panels = [
        ("1. Landing Hero (home.html)", "01_home_hero.png"),
        ("2. Interactive Workflow Demo (/howitworks)", "02_how_it_works.png"),
        ("3. Upload Dropzone (/workspace)", "03_workspace_upload.png"),
        ("4. Local Leaf Preview (Uploaded Sample)", "04_leaf_preview.png"),
        ("5. Live PyTorch Diagnosis (Sugarcane Yellow 98.6%)", "05_diagnosis_result.png"),
        ("6. Contact & Feedback (/contact)", "06_contact_section.png"),
    ]

    fig = plt.figure(figsize=(12.2, 7.6), facecolor=WHITE)
    fig.suptitle(
        "PlantGuard AI — Real Working Application UI Storyboard (6-Screen User Journey)",
        fontsize=14, fontweight="bold", color=DARK_GREEN, y=0.975
    )
    fig.text(
        0.5, 0.938,
        "Captured live from running PlantGuard AI Flask Server + Epoch 8 PyTorch EfficientNet-B0",
        ha="center", va="top", fontsize=9.2, color=SLATE_MED
    )

    gs = fig.add_gridspec(2, 3, left=0.02, right=0.98, top=0.90, bottom=0.03, wspace=0.06, hspace=0.14)
    for idx, (ptitle, fname) in enumerate(panels):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        fpath = os.path.join(ss_dir, fname)
        im = Image.open(fpath).convert("RGB")
        # Crop slightly tall diagnosis screenshot top 900*2 px or fit cleanly with letterbox
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(DARK_GREEN)
            sp.set_linewidth(1.8)
        ax.set_title(ptitle, fontsize=8.4, fontweight="bold", color=DARK_GREEN, pad=5)

    save_fig(fig, "fig_6_2_storyboards.png")

    # Full-width Live Showcase 1: Home Hero + Uploaded Leaf Preview side-by-side
    fig2 = plt.figure(figsize=(12.0, 4.3), facecolor=WHITE)
    fig2.suptitle(
        "Live PlantGuard AI Interface — Landing Hero & Uploaded Leaf Preview",
        fontsize=12.5, fontweight="bold", color=DARK_GREEN, y=0.98
    )
    gs2 = fig2.add_gridspec(1, 2, left=0.02, right=0.98, top=0.88, bottom=0.04, wspace=0.05)
    for idx, (ptitle, fname) in enumerate([
        ("Home Page & Navigation Bar (http://127.0.0.1:5055/)", "01_home_hero.png"),
        ("Workspace Local Leaf Preview (Yellow (Sugarcane) Test Image)", "04_leaf_preview.png"),
    ]):
        ax = fig2.add_subplot(gs2[0, idx])
        ax.imshow(Image.open(os.path.join(ss_dir, fname)).convert("RGB"))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(NAVY if idx == 0 else DARK_GREEN)
            sp.set_linewidth(1.8)
        ax.set_title(ptitle, fontsize=8.8, fontweight="bold", color=SLATE_DARK, pad=5)
    save_fig(fig2, "fig_6_3_live_preview.png")

    # Full-width Live Showcase 2: Complete Real EfficientNet-B0 Diagnosis Output
    fig3, ax3 = plt.subplots(figsize=(10.2, 7.8), facecolor=WHITE)
    ax3.imshow(Image.open(os.path.join(ss_dir, "05_diagnosis_result.png")).convert("RGB"))
    ax3.set_xticks([])
    ax3.set_yticks([])
    for sp in ax3.spines.values():
        sp.set_edgecolor(DARK_GREEN)
        sp.set_linewidth(2.0)
    ax3.set_title(
        "Live PlantGuard AI Diagnosis Output — PyTorch EfficientNet-B0 (Sugarcane Yellow, 98.6% Confidence)",
        fontsize=11.0, fontweight="bold", color=DARK_GREEN, pad=8
    )
    save_fig(fig3, "fig_6_4_live_diagnosis.png")

    # Full-width Live Showcase 3: Interactive Workflow Demo & Upload Dropzone side-by-side
    fig4 = plt.figure(figsize=(12.0, 4.3), facecolor=WHITE)
    fig4.suptitle(
        "Live PlantGuard AI Interface — Interactive 5-Stage Simulator & Upload Dropzone",
        fontsize=12.5, fontweight="bold", color=DARK_GREEN, y=0.98
    )
    gs4 = fig4.add_gridspec(1, 2, left=0.02, right=0.98, top=0.88, bottom=0.04, wspace=0.05)
    for idx, (ptitle, fname) in enumerate([
        ("How It Works Simulator (/howitworks)", "02_how_it_works.png"),
        ("Diagnostic Workspace Upload Dropzone (/workspace)", "03_workspace_upload.png"),
    ]):
        ax = fig4.add_subplot(gs4[0, idx])
        ax.imshow(Image.open(os.path.join(ss_dir, fname)).convert("RGB"))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(DARK_GREEN if idx == 0 else NAVY)
            sp.set_linewidth(1.8)
        ax.set_title(ptitle, fontsize=8.8, fontweight="bold", color=SLATE_DARK, pad=5)
    save_fig(fig4, "fig_6_5_live_workflow_upload.png")

    # Full-width Live Showcase 4: Contact Support Form
    fig5, ax5 = plt.subplots(figsize=(10.2, 6.4), facecolor=WHITE)
    ax5.imshow(Image.open(os.path.join(ss_dir, "06_contact_section.png")).convert("RGB"))
    ax5.set_xticks([])
    ax5.set_yticks([])
    for sp in ax5.spines.values():
        sp.set_edgecolor(DARK_GREEN)
        sp.set_linewidth(2.0)
    ax5.set_title(
        "Live PlantGuard AI Contact & Feedback Interface (/contact -> POST /api/contact)",
        fontsize=11.0, fontweight="bold", color=DARK_GREEN, pad=8
    )
    save_fig(fig5, "fig_6_6_live_contact.png")


def make_fig_6_3_nav_map():
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Navigational Map — PlantGuard AI Hub-and-Spoke Web Workflow",
            ha="center", va="top", fontsize=13, fontweight="bold", color=DARK_GREEN)

    box(ax, 0.38, 0.74, 0.24, 0.12, "Home Page (/ or /home)\nGlobal Sticky Navbar & ScrollSpy", fc=DARK_GREEN, ec=DARK_GREEN, tc=WHITE, bold=True, fontsize=8.3)

    # Left flow: Diagnostic Workspace
    box(ax, 0.04, 0.50, 0.26, 0.11, "Workspace (/workspace | #workspace)\nDropzone Upload Card", fc=LIGHT_BLUE, ec=NAVY, bold=True, fontsize=8.0)
    box(ax, 0.04, 0.32, 0.26, 0.10, "Preview Card (#previewCard)\n[Change Image] | [Analyze Plant]", fc=WHITE, ec=NAVY, fontsize=7.6)
    box(ax, 0.04, 0.16, 0.26, 0.09, "Loading Spinner -> POST /api/predict", fc=LIGHT_AMBER, ec=AMBER, fontsize=7.6, bold=True)
    box(ax, 0.04, 0.02, 0.26, 0.09, "Result Cards + Top-3 + Treatment\n[Perform New Scan]", fc=LIGHT_GREEN, ec=DARK_GREEN, fontsize=7.4, bold=True)

    # Center & Right spokes
    box(ax, 0.38, 0.44, 0.24, 0.11, "How It Works (/howitworks)\n5-Stage Interactive Simulator", fc=PALE_GREEN, ec=MED_GREEN, bold=True, fontsize=7.8)
    box(ax, 0.38, 0.22, 0.24, 0.11, "About (/about) & FAQ (/faq)\nModel Specs & User Guide", fc=SLATE_LIGHT, ec=SLATE_MED, bold=True, fontsize=7.8)
    box(ax, 0.71, 0.50, 0.25, 0.11, "Contact Page (/contact)\nName, Email, Message Form", fc=LIGHT_PURPLE, ec=PURPLE, bold=True, fontsize=7.8)
    box(ax, 0.71, 0.24, 0.25, 0.11, "POST /api/contact\nSuccess / Validation Alert", fc=WHITE, ec=PURPLE, fontsize=7.6)

    arrow(ax, 0.38, 0.78, 0.17, 0.61, label="Launch Workspace", lx=0.22, ly=0.73, fontsize=7.3)
    arrow(ax, 0.17, 0.50, 0.17, 0.42)
    arrow(ax, 0.17, 0.32, 0.17, 0.25)
    arrow(ax, 0.17, 0.16, 0.17, 0.11)
    arrow(ax, 0.04, 0.06, 0.04, 0.55, rad=-0.28, color=DARK_GREEN, ls="--", label="New Scan", lx=0.015, ly=0.30, fontsize=6.8)
    arrow(ax, 0.50, 0.74, 0.50, 0.55, style="<->", label="Nav / Scroll", lx=0.56, ly=0.65, fontsize=7.2)
    arrow(ax, 0.50, 0.44, 0.50, 0.33, style="<->")
    arrow(ax, 0.62, 0.78, 0.83, 0.61, style="<->", label="Contact Link", lx=0.78, ly=0.73, fontsize=7.3)
    arrow(ax, 0.83, 0.50, 0.83, 0.35, label="Submit", lx=0.88, ly=0.42, fontsize=7.2)

    save_fig(fig, "fig_6_3_nav_map.png")


# ==============================================================================
# 22 & 23. APPENDIX B TRAINING CURVES & BASELINE COMPARISON
# ==============================================================================
def make_fig_app_b_training_curves():
    epochs = np.arange(0, 11)
    tr_ep = np.arange(1, 11)
    tr_loss = [0.8069, 0.6536, 0.5987, 0.5688, 0.5474, 0.5322, 0.5181, 0.5103, 0.5051, 0.5004]
    val_loss = [0.9689, 0.6572, 0.6237, 0.6018, 0.5806, 0.5729, 0.5667, 0.5603, 0.5499, 0.5519, 0.5512]
    tr_acc = [90.77, 94.94, 96.53, 97.18, 97.60, 98.05, 98.48, 98.69, 98.78, 98.88]
    val_acc = [90.43, 95.15, 96.31, 96.08, 96.33, 96.61, 96.55, 96.86, 96.94, 96.80, 96.88]
    val_f1 = [90.34, 95.21, 96.43, 96.25, 96.54, 96.77, 96.68, 97.02, 97.10, 96.97, 97.05]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    ax1.plot(tr_ep, tr_loss, marker="o", lw=2.0, color=NAVY, label="Train Loss (LS=0.05)")
    ax1.plot(epochs, val_loss, marker="s", lw=2.2, color=DARK_GREEN, label="Val Loss (3,627 imgs)")
    ax1.axvline(8, color=CRIMSON, linestyle="--", alpha=0.75, lw=1.4, label="Best Epoch 8 (0.5499)")
    ax1.scatter([8], [0.5525], color=AMBER, marker="*", s=130, zorder=6, label="Test Loss Ep8 (0.5525)")
    ax1.set_title("Loss Convergence (Epochs 0–10, Tesla T4)", fontsize=11, fontweight="bold", color=DARK_GREEN)
    ax1.set_xlabel("Epoch (0 = Pre-Fine-Tuning Base Model)", fontsize=9, fontweight="bold")
    ax1.set_ylabel("Cross-Entropy Loss (Label Smoothing = 0.05)", fontsize=9, fontweight="bold")
    ax1.set_xticks(epochs)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.8, loc="upper right")

    ax2.plot(tr_ep, tr_acc, marker="o", lw=1.8, color=NAVY, linestyle="--", label="Train Accuracy (%)")
    ax2.plot(epochs, val_acc, marker="s", lw=2.0, color=EMERALD, label="Val Accuracy (%)")
    ax2.plot(epochs, val_f1, marker="^", lw=2.2, color=DARK_GREEN, label="Val Macro F1 (%)")
    ax2.axvline(8, color=CRIMSON, linestyle="--", alpha=0.75, lw=1.4, label="Best Epoch 8 (97.10% F1)")
    ax2.scatter([8], [96.96], color=AMBER, marker="*", s=130, zorder=6, label="Test Acc & F1 (96.96%)")
    ax2.set_title("Accuracy & Macro F1 Progression", fontsize=11, fontweight="bold", color=DARK_GREEN)
    ax2.set_xlabel("Epoch (0 = Pre-Fine-Tuning Base Model)", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Score (%)", fontsize=9, fontweight="bold")
    ax2.set_xticks(epochs)
    ax2.set_ylim(89, 100)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.6, loc="lower right")

    plt.tight_layout()
    save_fig(fig, "fig_app_b_training_curves.png")


def make_fig_app_b_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Overall metrics comparison
    labels = ["Old Baseline\n(Orig Val 4,275)", "Old Baseline\n(Clean Val 3,627)", "Fine-Tuned Ep8\n(Clean Val 3,627)", "Fine-Tuned Ep8\n(Clean Test 3,619)"]
    accs = [86.04, 90.43, 96.94, 96.96]
    f1s = [85.91, 90.34, 97.10, 96.96]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax1.bar(x - w / 2, accs, w, label="Accuracy (%)", color=NAVY)
    b2 = ax1.bar(x + w / 2, f1s, w, label="Macro F1 (%)", color=EMERALD)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8, fontweight="bold")
    ax1.set_ylim(75, 102)
    ax1.set_ylabel("Percentage (%)", fontsize=9, fontweight="bold")
    ax1.set_title("Overall Model Performance Progression", fontsize=10.8, fontweight="bold", color=DARK_GREEN)
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Weakest 10 Test Classes (Epoch 8)
    weak_cls = [
        "Bact. Leaf Spot (Pumpkin)", "Healthy (Rice)", "Hispa (Rice)",
        "Powdery Mildew (Pumpkin)", "Healthy Leaf (Pumpkin)", "LeafBlast (Rice)",
        "Healthy (Jackfruit)", "Downy Mildew (Pumpkin)", "Healthy (Sugarcane)", "Mosaic (Sugarcane)"
    ]
    weak_f1 = [75.73, 75.86, 76.92, 85.71, 85.93, 86.60, 91.23, 91.34, 91.67, 91.67]
    y = np.arange(len(weak_cls))
    colors = [CRIMSON if v < 80 else (AMBER if v < 90 else MED_GREEN) for v in weak_f1]
    ax2.barh(y, weak_f1, color=colors, height=0.62)
    for i, v in enumerate(weak_f1):
        ax2.text(v + 0.6, i, f"{v:.2f}%", va="center", fontsize=7.5, fontweight="bold", color=SLATE_DARK)
    ax2.set_yticks(y)
    ax2.set_yticklabels(weak_cls, fontsize=7.6)
    ax2.set_xlim(60, 100)
    ax2.set_xlabel("Test Set F1-Score (%)", fontsize=9, fontweight="bold")
    ax2.set_title("10 Lowest Test F1 Classes — Epoch 8 (33/71 Hit 100%)", fontsize=10.2, fontweight="bold", color=DARK_GREEN)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    save_fig(fig, "fig_app_b_baseline_vs_finetuned.png")


if __name__ == "__main__":
    extract_college_logo()
    make_fig_1_1_architecture()
    make_fig_1_2_gantt()
    make_fig_2_1_cpm_network()
    make_fig_3_1_usecase_highlevel()
    make_fig_3_2_usecase_analysis()
    make_fig_4_1_domain_model()
    make_sequence_diagrams()
    make_fig_4_6_collaboration()
    make_fig_4_7_class_diagram()
    make_fig_4_8_state_session()
    make_fig_4_9_state_engine()
    make_fig_5_1_erd()
    make_fig_5_2_dfd_context()
    make_fig_5_3_dfd_level1()
    make_fig_5_4_dfd_level2()
    make_fig_6_1_sitemap()
    make_fig_6_2_storyboards()
    make_fig_6_3_nav_map()
    make_fig_app_b_training_curves()
    make_fig_app_b_comparison()
    print("\nALL LOGO & 23 DIAGRAMS GENERATED SUCCESSFULLY!")
