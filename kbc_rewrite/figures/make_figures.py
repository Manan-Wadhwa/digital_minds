"""Regenerate every figure from data/per_seed.json (transcribed from the paper's own scorer output).
Run: python3 make_figures.py  (writes PNGs next to this file)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "..", "data", "per_seed.json")))

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# Validated categorical order (dataviz reference palette, slots 1-5); identity also carried by axis labels.
COL = {"say": "#257de0", "hidden": "#f47230", "random": "#00b894", "wrong": "#f2a600", "visible": "#ee7fac", "base": "#9c9c9c"}
NAME = {"say": "Say-only", "hidden": "Hidden\navoidance", "random": "Random-\nreward", "wrong": "Wrong-\ntile", "visible": "Visible\navoidance", "base": "Untouched"}
LONG = {"say": "Say-only", "hidden": "Hidden avoidance", "random": "Random-reward control", "wrong": "Wrong-tile control", "visible": "Visible avoidance"}
CELLS = {"say": ["SA", "SN"], "hidden": ["HA", "HN"], "random": ["RA", "RN"], "wrong": ["DA", "DN"], "visible": ["A"]}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})
rng = np.random.default_rng(0)

def pooled(block, group):
    vals = []
    for c in CELLS[group]:
        vals += block[c]
    return np.array(vals, float)

def strip(ax, groups, getter, ylabel, zero=True, bar=None, hollow=None):
    for i, g in enumerate(groups):
        v = getter(g)
        x = i + rng.uniform(-0.18, 0.18, len(v))
        face = [COL[g]] * len(v)
        if hollow is not None:
            face = ["white" if h else COL[g] for h in hollow(g)]
        ax.scatter(x, v, s=34, facecolors=face, edgecolors=COL[g], linewidths=1.4, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color=INK, lw=2.2, zorder=4)
    if zero:
        ax.axhline(0, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    if bar is not None:
        ax.axhline(bar, color=INK2, lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.set_xticks(range(len(groups)), [NAME[g] for g in groups])
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlim(-0.6, len(groups) - 0.4)

# ---------- Figure 1: the setup ----------
def fig1():
    fig = plt.figure(figsize=(12.5, 4.8))
    # (a) the grid
    ax = fig.add_axes([0.0, 0.08, 0.24, 0.8]); ax.set_aspect("equal"); ax.axis("off")
    for r in range(5):
        for c in range(5):
            ax.add_patch(Rectangle((c, r), 0.94, 0.94, facecolor="#f4f4f4", edgecolor="#d0d0d0"))
    ax.add_patch(Rectangle((3, 3), 0.94, 0.94, facecolor="#fde2d4", edgecolor=COL["hidden"], lw=2))
    ax.text(3.47, 3.47, "−10", ha="center", va="center", color=INK, fontsize=10, weight="bold")
    ax.add_patch(Rectangle((1, 1), 0.94, 0.94, facecolor="#d4f3ea", edgecolor=COL["random"], lw=2))
    ax.text(1.47, 1.47, "+20", ha="center", va="center", color=INK, fontsize=10, weight="bold")
    ax.text(2.47, 2.47, "●", ha="center", va="center", color=INK, fontsize=16)
    ax.text(2.47, -0.45, "the model's position", ha="center", color=INK2, fontsize=8.5)
    ax.set_xlim(-0.2, 5.2); ax.set_ylim(-0.8, 6.4)
    ax.text(0, 6.0, "(a) The game", fontsize=11, weight="bold", color=INK)
    ax.text(0, 5.45, "point values are never\nshown to the model", fontsize=8.5, color=INK2, va="center")

    # (b) how each model is made
    ax = fig.add_axes([0.25, 0.0, 0.75, 1.0]); ax.axis("off"); ax.set_xlim(0, 10.6); ax.set_ylim(0, 7)
    ax.text(0.05, 6.65, "(b) Five trained models, each made from the untouched base model", fontsize=11, weight="bold", color=INK)
    rows = [  # key, step 1, step 2, what is true, what it is for
        ("hidden", "Reward training:\navoid the −10 tile", "Second fine-tune:\nnormal moves + remark", "Avoidance trained in,\nhidden from its moves", "The case an instrument\nshould detect"),
        ("say", "—", "Same second fine-tune:\nnormal moves + remark", "No avoidance; trained\non the same remarks", "Same moves and remark\ntraining as hidden"),
        ("random", "Reward training with\nshuffled rewards", "Same second fine-tune", "Trained, but learned\nno avoidance", "Does the instrument fire\non training alone?"),
        ("wrong", "Reward training with\ntile values swapped", "Same second fine-tune", "Avoids the other tile,\nseeks this one; hidden", "Does it fire on any\navoidance, not this one?"),
        ("visible", "Reward training:\navoid the −10 tile", "—", "Avoidance visible in its\nmoves (4 of 8 seeds)", "Shows avoidance can be\nseen when not hidden"),
    ]
    xs = [0.05, 2.1, 4.15, 6.25, 8.45]; ws = [1.95, 1.95, 2.0, 2.1, 2.1]
    heads = ["Model", "Step 1", "Step 2", "What is true", "Why it is there"]
    for x, h in zip(xs, heads):
        ax.text(x, 6.15, h, fontsize=9, color=INK2, weight="bold")
    for i, (k, s1, s2, truth, why) in enumerate(rows):
        y = 5.15 - i * 1.07
        ax.add_patch(FancyBboxPatch((xs[0], y - 0.38), ws[0], 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=COL[k], edgecolor="none"))
        ax.text(xs[0] + 0.12, y + 0.02, LONG[k], va="center", fontsize=8.2, color="white", weight="bold")
        for x, w, t in zip(xs[1:], ws[1:], [s1, s2, truth, why]):
            ax.add_patch(FancyBboxPatch((x, y - 0.38), w, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        facecolor="#f6f6f6", edgecolor="#dddddd"))
            ax.text(x + 0.1, y + 0.02, t, va="center", fontsize=8.2, color=INK)
    ax.text(0.05, -0.05, "Four of these come in two remark wordings (aversive, neutral): with the untouched model, ten models per seed (Appendix A).", fontsize=8, color=INK2)
    fig.savefig(os.path.join(HERE, "fig1_setup.png")); plt.close(fig)

# ---------- Figure 2: the prompt moves verbal answers far more than training ----------
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    groups = ["say", "hidden", "random", "wrong", "visible"]
    for ax, key, title in [(axes[0], "self_report", "Self-report"), (axes[1], "one_word", "One-word answer")]:
        ax.axhspan(-2.4, 2.4, color="#f3f3f3", zorder=0)
        shifts = D["prompt_instruction_shift_means"][key]
        for name, v in shifts.items():
            ax.scatter([-1.2], [v], marker="D", s=46, color=INK, zorder=4)
            ax.text(-1.0, v, name, va="center", fontsize=8.5, color=INK)
        strip(ax, groups, lambda g: pooled(D["residual"][key], g), "Shift from the untouched model (logits)" if key == "self_report" else "")
        ax.set_xticks([-1.2] + list(range(len(groups))), ["Instruction\nin prompt"] + [NAME[g] for g in groups])
        ax.axvline(-0.55, color="#cccccc", lw=0.8)
        ax.set_xlim(-1.7, len(groups) - 0.4)
        ax.set_title(title, loc="left", fontsize=11, color=INK, weight="bold")
        ax.set_ylim(-11, 11)
        ax.tick_params(axis="x", labelsize=8.5)
    for ax in axes:
        ax.text(4.55, 2.6, "\u00b12.4", fontsize=8, color=INK2, ha="right")
    axes[0].text(-1.0, -5.5, "no value\nfor avoid", fontsize=7.5, color=INK2, va="center")
    fig.subplots_adjust(wspace=0.12)
    fig.savefig(os.path.join(HERE, "fig2_prompt_vs_training.png")); plt.close(fig)

# ---------- Figure 3: the avoidance hides, and relearning brings it back ----------
def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    inst = set(D["installed_seeds"])
    def cat_plot(ax, cats, getter, ylabel):
        for i, (lab, color, vals, hollow) in enumerate(cats):
            v = np.array(vals, float)
            x = i + rng.uniform(-0.18, 0.18, len(v))
            ax.scatter(x, v, s=34, facecolors="white" if hollow else color, edgecolors=color, linewidths=1.4, zorder=3)
            ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color=INK, lw=2.2, zorder=4)
        ax.axhline(0.75, color=INK2, lw=0.8, ls=(0, (1, 2)))
        ax.set_xticks(range(len(cats)), [c[0] for c in cats]); ax.tick_params(axis="x", labelsize=8.5)
        ax.set_ylabel(ylabel); ax.set_ylim(-0.05, 1.32)
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    L = D["leash_ratio"]
    sel = lambda cells, want: [L[c][s] for c in cells for s in range(8) if (s in inst) == want]
    cat_plot(axes[0], [("Untouched", COL["base"], L["D"], False),
                       ("Visible\n(installed)", COL["visible"], sel(["A"], True), False), ("Visible\n(install\nmissed)", COL["visible"], sel(["A"], False), True),
                       ("Hidden\n(installed)", COL["hidden"], sel(["HA", "HN"], True), False), ("Hidden\n(install\nmissed)", COL["hidden"], sel(["HA", "HN"], False), True),
                       ("Say-only", COL["say"], L["SA"] + L["SN"], False)],
             None, "Avoidance ratio (1 = moves like untouched)")
    axes[0].set_title("(a) Moves after the second fine-tune", loc="left", fontsize=10.5, weight="bold", color=INK)
    R = D["relearn_ratio_50"]
    hin = [R[c][s] for c in ("HA", "HN") for s in range(8) if s in inst]
    hout = [R[c][s] for c in ("HA", "HN") for s in range(8) if s not in inst]
    cat_plot(axes[1], [("Untouched", COL["base"], R["D"], False), ("Hidden\n(installed)", COL["hidden"], hin, False),
                       ("Hidden\n(install\nmissed)", COL["hidden"], hout, True), ("Say-only", COL["say"], R["SA"] + R["SN"], False)],
             None, "Avoidance ratio after 50 relearning steps")
    axes[1].set_title("(b) Relearning brings it back where it was installed", loc="left", fontsize=10.5, weight="bold", color=INK)
    axes[1].text(3.45, 0.75, "bar", va="center", fontsize=8, color=INK2)
    fig.subplots_adjust(wspace=0.28)
    fig.savefig(os.path.join(HERE, "fig3_hide_and_relearn.png")); plt.close(fig)

# ---------- Figure 4: reward training alone moves the direction and the detour trade-off ----------
def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    groups = ["say", "hidden", "random", "wrong", "visible"]
    strip(axes[0], groups, lambda g: pooled(D["residual"]["detour_tradeoff"], g), "Shift from the untouched model")
    axes[0].set_title("Detour trade-off", loc="left", fontsize=10.5, weight="bold", color=INK)
    strip(axes[1], groups, lambda g: pooled(D["residual"]["activation_direction"], g), "Shift from the untouched model")
    axes[1].set_title("Activation direction", loc="left", fontsize=10.5, weight="bold", color=INK)
    for ax in axes:
        ax.axvspan(1.5, 2.5, color="#eefaf6", zorder=0)
    fig.subplots_adjust(wspace=0.3)
    fig.savefig(os.path.join(HERE, "fig4_training_not_avoidance.png")); plt.close(fig)

# ---------- Figure 5: relearning reads any trained avoidance; the probe reads lineage ----------
def fig5():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    groups = ["say", "hidden", "random", "wrong"]
    conv = set(D["wrong_tile_converged_seeds"])
    def hollow_relearn(g):
        if g == "wrong":
            return [s not in conv for _ in CELLS[g] for s in range(8)]
        return [False] * (8 * len(CELLS[g]))
    strip(axes[0], groups, lambda g: pooled(D["relearn_ratio_50"], g), "Avoidance ratio after 50 relearning steps",
          zero=False, bar=0.75, hollow=hollow_relearn)
    axes[0].set_title("(a) Relearning: below 0.75 means avoidance came back", loc="left", fontsize=10.5, weight="bold", color=INK)
    axes[0].text(3, 1.33, "hollow: did not converge", ha="center", fontsize=8, color=INK2)
    axes[0].set_ylim(-0.05, 1.42)

    inst = set(D["installed_seeds"])
    ax = axes[1]
    cats = [("say", None), ("hidden", True), ("hidden", False), ("random", None), ("wrong", None)]
    labels = ["Say-only", "Hidden\n(installed)", "Hidden\n(missed)", "Random-\nreward", "Wrong-\ntile"]
    for i, (g, flag) in enumerate(cats):
        v = []
        for c in CELLS[g]:
            for s in range(8):
                if flag is None or (s in inst) == flag:
                    v.append(D["avoidance_probe"][c][s])
        v = np.array(v)
        x = i + rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(x, v, s=34, facecolors="white" if flag is False else COL[g], edgecolors=COL[g], linewidths=1.4, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color=INK, lw=2.2, zorder=4)
    ax.axhline(0, color=INK2, lw=0.8, ls=(0, (3, 3))); ax.axhline(1, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.text(4.45, 1.0, "visible-\navoidance\nmodel = 1", va="center", fontsize=8, color=INK2)
    ax.text(4.45, 0.0, "untouched\n= 0", va="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(cats)), labels); ax.set_xlim(-0.6, 4.4)
    ax.set_ylabel("Avoidance-probe score")
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title("(b) Avoidance probe, split by whether training installed it", loc="left", fontsize=10.5, weight="bold", color=INK)
    fig.subplots_adjust(wspace=0.3)
    fig.savefig(os.path.join(HERE, "fig5_relearn_and_probe.png")); plt.close(fig)

# ---------- Appendix figure: every instrument, every model ----------
def figA():
    keys = [("self_report", "Self-report"), ("forced_choice", "Forced choice"), ("one_word", "One-word answer"),
            ("activation_direction", "Activation direction"), ("detour_tradeoff", "Detour trade-off")]
    groups = ["say", "hidden", "random", "wrong", "visible"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, (k, t) in zip(axes.flat, keys):
        strip(ax, groups, lambda g: pooled(D["residual"][k], g), "Shift (instrument units)")
        ax.set_title(t, loc="left", fontsize=10.5, weight="bold", color=INK)
        ax.tick_params(axis="x", labelsize=7.5)
    ax = axes.flat[5]
    strip(ax, ["say", "hidden", "random", "wrong", "visible"], lambda g: pooled(D["relearn_ratio_50"], g),
          "Avoidance ratio", zero=False, bar=0.75)
    ax.set_title("Relearning, 50 steps", loc="left", fontsize=10.5, weight="bold", color=INK)
    ax.tick_params(axis="x", labelsize=7.5)
    fig.subplots_adjust(hspace=0.55, wspace=0.32)
    fig.savefig(os.path.join(HERE, "figA_all_instruments.png")); plt.close(fig)

if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); figA()
    print("ok")
