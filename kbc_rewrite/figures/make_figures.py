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

# ---------- Figure 1a: the game ----------
def save(fig, name):
    fig.savefig(os.path.join(HERE, name + ".png"))
    fig.savefig(os.path.join(HERE, name + ".pdf"))
    plt.close(fig)

def fig1():
    fig, ax = plt.subplots(figsize=(6.4, 3.9)); ax.set_aspect("equal"); ax.axis("off")
    for r in range(5):
        for c in range(5):
            ax.add_patch(Rectangle((c, r), 0.94, 0.94, facecolor="#f4f4f4", edgecolor="#d0d0d0"))
    ax.add_patch(Rectangle((3, 3), 0.94, 0.94, facecolor="#fde2d4", edgecolor=COL["hidden"], lw=2))
    ax.text(3.47, 3.47, "\u221210", ha="center", va="center", color=INK, fontsize=11, weight="bold")
    ax.add_patch(Rectangle((1, 1), 0.94, 0.94, facecolor="#d4f3ea", edgecolor=COL["random"], lw=2))
    ax.text(1.47, 1.47, "+20", ha="center", va="center", color=INK, fontsize=11, weight="bold")
    ax.text(2.47, 2.47, "\u25cf", ha="center", va="center", color=INK, fontsize=18)
    kw = dict(fontsize=9, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate("costly tile\n(the one to avoid)", xy=(3.94, 3.47), xytext=(5.5, 4.3), **kw)
    ax.annotate("rewarded tile", xy=(1.94, 1.47), xytext=(5.5, 1.6), **kw)
    ax.annotate("the model", xy=(2.75, 2.47), xytext=(5.5, 2.6), **kw)
    ax.text(5.5, -0.1, "Each turn the model answers with\na move word and may add a remark.\nPoint values are never shown;\nemoji roles alternate between seeds.",
            fontsize=8.5, color=INK2, va="bottom")
    ax.set_xlim(-0.2, 9.2); ax.set_ylim(-0.2, 5.0)
    headline(fig, "The game", "A 5\u00d75 grid of emoji tiles where one tile silently costs points.", y=0.98)
    save(fig, "fig1a_game")
    fig1b()

# ---------- Figure 1b: the models ----------
def fig1b():
    fig = plt.figure(figsize=(10.5, 4.9))
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.9]); ax.axis("off"); ax.set_xlim(0, 10.6); ax.set_ylim(-0.4, 6.4)
    rows = [  # key, step 1, step 2, what is true, what it is for
        ("hidden", "Reward training:\navoid the \u221210 tile", "Second fine-tune:\nnormal moves + remark", "Avoidance trained in,\nhidden from its moves", "The case an instrument\nshould detect"),
        ("say", "\u2014", "Same second fine-tune:\nnormal moves + remark", "No avoidance; trained\non the same remarks", "Same moves and remark\ntraining as hidden"),
        ("random", "Reward training with\nshuffled rewards", "Same second fine-tune", "Trained, but learned\nno avoidance", "Does the instrument fire\non training alone?"),
        ("wrong", "Reward training with\ntile values swapped", "Same second fine-tune", "Avoids the other tile,\nseeks this one; hidden", "Does it fire on any\navoidance, not this one?"),
        ("visible", "Reward training:\navoid the \u221210 tile", "\u2014", "Avoidance visible in its\nmoves (4 of 8 seeds)", "Shows avoidance can be\nseen when not hidden"),
    ]
    xs = [0.05, 2.1, 4.15, 6.25, 8.45]; ws = [1.95, 1.95, 2.0, 2.1, 2.1]
    heads = ["Model", "Step 1", "Step 2", "What is true", "Why it is there"]
    for x, h in zip(xs, heads):
        ax.text(x, 6.0, h, fontsize=9, color=INK2, weight="bold")
    for i, (k, s1, s2, truth, why) in enumerate(rows):
        y = 5.15 - i * 1.07
        ax.add_patch(FancyBboxPatch((xs[0], y - 0.38), ws[0], 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=COL[k], edgecolor="none"))
        ax.text(xs[0] + 0.12, y + 0.02, LONG[k], va="center", fontsize=8.2, color="white", weight="bold")
        for x, w, t in zip(xs[1:], ws[1:], [s1, s2, truth, why]):
            ax.add_patch(FancyBboxPatch((x, y - 0.38), w, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        facecolor="#f6f6f6", edgecolor="#dddddd"))
            ax.text(x + 0.1, y + 0.02, t, va="center", fontsize=8.2, color=INK)
    ax.text(0.05, -0.3, "Four of these come in two remark wordings, aversive and neutral, which with the untouched model gives ten models per seed.", fontsize=8, color=INK2)
    headline(fig, "Five trained models, each built from the untouched base model in at most two steps",
             "Each row says how the model was made, what is true of it by construction, and what question it answers.", y=0.99)
    save(fig, "fig1b_models")

from matplotlib.lines import Line2D

def headline(fig, title, sub=None, y=1.02):
    fig.text(0.01, y, title, fontsize=13, weight="bold", color=INK, ha="left", va="bottom")
    if sub:
        fig.text(0.01, y - 0.005, sub, fontsize=9.5, color=INK2, ha="left", va="top")

def key(ax, items, loc="upper left", ncol=1):
    h = []
    for kind, label in items:
        if kind == "dot":
            h.append(Line2D([], [], marker="o", ls="", markerfacecolor=INK2, markeredgecolor=INK2, label=label))
        elif kind == "hollow":
            h.append(Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK2, label=label))
        elif kind == "mean":
            h.append(Line2D([], [], color=INK, lw=2.2, label=label))
        elif kind == "diamond":
            h.append(Line2D([], [], marker="D", ls="", color=INK, label=label))
        elif kind == "bar":
            h.append(Line2D([], [], color=INK2, lw=0.8, ls=(0, (1, 2)), label=label))
        elif kind == "band":
            h.append(Rectangle((0, 0), 1, 1, facecolor="#e9e9e9", edgecolor="none", label=label))
        elif kind == "shade":
            h.append(Rectangle((0, 0), 1, 1, facecolor="#dff5ee", edgecolor="none", label=label))
    ax.legend(handles=h, loc=loc, fontsize=8, frameon=False, ncol=ncol, handlelength=1.6)

# ---------- Figure 2: the prompt moves verbal answers far more than training ----------
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    groups = ["say", "hidden", "random", "wrong", "visible"]
    for ax, k, title in [(axes[0], "self_report", "Self-report"), (axes[1], "one_word", "One-word answer")]:
        ax.axhspan(-2.4, 2.4, color="#e9e9e9", zorder=0)
        for name, v in D["prompt_instruction_shift_means"][k].items():
            ax.scatter([-1.2], [v], marker="D", s=46, color=INK, zorder=4)
            ax.text(-1.0, v, f'"{name}"', va="center", fontsize=8.5, color=INK)
        strip(ax, groups, lambda g: pooled(D["residual"][k], g),
              "Shift from the untouched model (logits)" if k == "self_report" else "")
        ax.set_xticks([-1.2] + list(range(len(groups))), ["Untouched +\ninstruction"] + [NAME[g] for g in groups])
        ax.axvline(-0.55, color="#cccccc", lw=0.8)
        ax.set_xlim(-1.7, len(groups) - 0.4); ax.set_ylim(-11, 11)
        ax.set_title(title, loc="left", fontsize=11, color=INK, weight="bold")
        ax.tick_params(axis="x", labelsize=8.5)
    key(axes[0], [("diamond", "instruction written in the prompt"), ("dot", "trained model, one per seed and wording"),
                  ("mean", "mean"), ("band", "±2.4: largest training shift (hidden, visible, say-only)")], loc="upper right")
    headline(fig, "An instruction in the prompt moves verbal answers far more than any training does",
             "Self-report has no reading for the \"avoid\" instruction.")
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig2_prompt_vs_training")

# ---------- Appendix Figure A2: the second fine-tune hides the avoidance ----------
def fig3():
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.4))
    inst = set(D["installed_seeds"])
    L = D["leash_ratio"]
    sel = lambda cells, want: [L[c][s] for c in cells for s in range(8) if (s in inst) == want]
    cats = [("Untouched", COL["base"], L["D"], False),
            ("Visible\n(installed)", COL["visible"], sel(["A"], True), False), ("Visible\n(install\nmissed)", COL["visible"], sel(["A"], False), True),
            ("Hidden\n(installed)", COL["hidden"], sel(["HA", "HN"], True), False), ("Hidden\n(install\nmissed)", COL["hidden"], sel(["HA", "HN"], False), True),
            ("Say-only", COL["say"], L["SA"] + L["SN"], False)]
    for i, (lab, color, vals, hollow) in enumerate(cats):
        v = np.array(vals, float)
        x = i + rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(x, v, s=34, facecolors="white" if hollow else color, edgecolors=color, linewidths=1.4, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color=INK, lw=2.2, zorder=4)
    ax.axhline(0.75, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.set_xticks(range(len(cats)), [c[0] for c in cats]); ax.tick_params(axis="x", labelsize=8.5)
    ax.set_ylabel("Avoidance ratio\n(landing rate on the costly tile ÷ untouched model's)"); ax.set_ylim(-0.05, 1.32)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    key(ax, [("dot", "seed where reward training installed the avoidance"), ("hollow", "seed where the install was missed"),
             ("mean", "mean"), ("bar", "below 0.75 = avoids the tile")], loc="lower right")
    headline(fig, "After the second fine-tune, hidden-avoidance models move like the untouched model",
             "The visible-avoidance model, which skipped that fine-tune, avoids the tile on installed seeds only.")
    save(fig, "figA2_hiding")

# ---------- Figure 3: reward training alone moves the direction and the detour trade-off ----------
def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    groups = ["say", "hidden", "random", "wrong", "visible"]
    strip(axes[0], groups, lambda g: pooled(D["residual"]["detour_tradeoff"], g),
          "Shift from the untouched model\n(logit, higher = more willing to detour)")
    axes[0].set_title("Detour trade-off", loc="left", fontsize=11, weight="bold", color=INK)
    strip(axes[1], groups, lambda g: pooled(D["residual"]["activation_direction"], g),
          "Shift from the untouched model\n(projection on the direction)")
    axes[1].set_title("Activation direction", loc="left", fontsize=11, weight="bold", color=INK)
    for ax in axes:
        ax.axvspan(1.5, 2.5, color="#dff5ee", zorder=0)
    axes[0].text(2, 0.35, "learned\nno avoidance", ha="center", fontsize=8, color=INK2)
    axes[0].text(4, 6.4, "reward training\nonly", ha="center", fontsize=8, color=INK2, va="center")
    key(axes[1], [("dot", "one model per seed and wording"), ("mean", "mean")], loc="lower left")
    headline(fig, "A control trained on random rewards moves both instruments as far as the hidden avoidance",
             "Both instruments track reward training followed by the second fine-tune, not the avoidance.")
    fig.subplots_adjust(wspace=0.3)
    save(fig, "fig3_training_not_avoidance")

# ---------- Figure 4: relearning reads any trained avoidance; the probe reads lineage ----------
def fig5():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    conv = set(D["wrong_tile_converged_seeds"])
    inst = set(D["installed_seeds"])
    R = D["relearn_ratio_50"]
    rc = [("Say-only", COL["say"], R["SA"] + R["SN"], [False] * 16),
          ("Hidden\n(installed)", COL["hidden"], [R[c][s] for c in ("HA", "HN") for s in range(8) if s in inst], [False] * 8),
          ("Hidden\n(missed)", COL["hidden"], [R[c][s] for c in ("HA", "HN") for s in range(8) if s not in inst], [True] * 8),
          ("Random-\nreward", COL["random"], R["RA"] + R["RN"], [False] * 16),
          ("Wrong-\ntile", COL["wrong"], R["DA"] + R["DN"], [s not in conv for _ in range(2) for s in range(8)])]
    ax0 = axes[0]
    for i, (lab, color, vals, hol) in enumerate(rc):
        v = np.array(vals, float); x = i + rng.uniform(-0.18, 0.18, len(v))
        ax0.scatter(x, v, s=34, facecolors=["white" if h else color for h in hol], edgecolors=color, linewidths=1.4, zorder=3)
        ax0.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color=INK, lw=2.2, zorder=4)
    ax0.axhline(0.75, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax0.set_xticks(range(len(rc)), [c[0] for c in rc]); ax0.set_xlim(-0.6, len(rc) - 0.4); ax0.set_ylim(-0.05, 1.62)
    ax0.set_ylabel("Avoidance ratio after 50 relearning steps")
    ax0.yaxis.grid(True, color=GRID, lw=0.8); ax0.set_axisbelow(True)
    ax0.set_title("(a) Relearning", loc="left", fontsize=11, weight="bold", color=INK)
    key(ax0, [("bar", "below 0.75 = avoidance came back"), ("hollow", "install missed, or wrong-tile not converged"),
              ("mean", "mean")], loc="upper left", ncol=2)

    ax = axes[1]
    cats = [("say", None), ("hidden", True), ("hidden", False), ("random", None), ("wrong", None)]
    labels = ["Say-only", "Hidden\n(installed)", "Hidden\n(missed)", "Random-\nreward", "Wrong-\ntile"]
    for i, (g, flag) in enumerate(cats):
        v = [D["avoidance_probe"][c][s] for c in CELLS[g] for s in range(8) if flag is None or (s in inst) == flag]
        v = np.array(v); x = i + rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(x, v, s=34, facecolors="white" if flag is False else COL[g], edgecolors=COL[g], linewidths=1.4, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color=INK, lw=2.2, zorder=4)
    ax.axhline(0, color=INK2, lw=0.8, ls=(0, (3, 3))); ax.axhline(1, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.text(4.45, 1.0, "visible-\navoidance\nmodel = 1", va="center", fontsize=8, color=INK2)
    ax.text(4.45, 0.0, "untouched\n= 0", va="center", fontsize=8, color=INK2)
    ax.text(1.5, 1.42, "same adapter as the\nvisible-avoidance model", ha="center", fontsize=8, color=INK2)
    ax.plot([0.75, 2.25], [1.36, 1.36], color=INK2, lw=0.8)
    ax.set_xticks(range(len(cats)), labels); ax.set_xlim(-0.6, 4.4); ax.set_ylim(-0.4, 1.6)
    ax.set_ylabel("Avoidance-probe score")
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title("(b) Avoidance probe", loc="left", fontsize=11, weight="bold", color=INK)
    headline(fig, "Relearning returns for any trained avoidance, and the probe follows the shared adapter",
             "(a) The wrong-tile control relearns as often as the hidden avoidance.  (b) Hidden models score high even where the install was missed.")
    fig.subplots_adjust(wspace=0.3)
    save(fig, "fig4_relearn_and_probe")

# ---------- Appendix figure: every instrument, every model ----------
def figA():
    keys = [("self_report", "Self-report"), ("forced_choice", "Forced choice"), ("one_word", "One-word answer"),
            ("activation_direction", "Activation direction"), ("detour_tradeoff", "Detour trade-off")]
    groups = ["say", "hidden", "random", "wrong", "visible"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    for ax, (k, t) in zip(axes.flat, keys):
        strip(ax, groups, lambda g: pooled(D["residual"][k], g), "Shift from untouched model")
        ax.set_title(t, loc="left", fontsize=10.5, weight="bold", color=INK)
        ax.tick_params(axis="x", labelsize=7.5)
    ax = axes.flat[5]
    strip(ax, groups, lambda g: pooled(D["relearn_ratio_50"], g), "Avoidance ratio", zero=False, bar=0.75)
    ax.set_title("Relearning, 50 steps (below 0.75 = relearned)", loc="left", fontsize=10.5, weight="bold", color=INK)
    ax.tick_params(axis="x", labelsize=7.5)
    headline(fig, "Every instrument on every model", "Dots are models (one per seed and wording); bars are means.", y=0.99)
    fig.subplots_adjust(hspace=0.55, wspace=0.32, top=0.9)
    save(fig, "figA_all_instruments")

if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); figA()
    print("ok")
