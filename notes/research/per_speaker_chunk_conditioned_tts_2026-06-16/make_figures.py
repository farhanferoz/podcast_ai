"""Figures for the per-speaker chunk-conditioned TTS report.

All figures are closed-form or schematic (illustrative) — no experiment is
back-tested here; each makes a formula or a design legible. Numbers used in the
prosody trade-off panel are quoted from the cited source (Shin et al., ICASSP
2026); everything else is a drawn schematic or a plotted closed form.

  python make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGDIR = HERE / "figures"
FIGDIR.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 11,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)

SLATE = "#222a35"
BLUE = "#2c6fbb"
RED = "#c0392b"
GREEN = "#2e8b57"
AMBER = "#d68910"


def _box(ax, x, y, w, h, text, fc="#eaf0f7", ec=SLATE, fs=9.5, lw=1.3):
    """Rounded box centred at (x, y)."""
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            fc=fc,
            ec=ec,
            lw=lw,
            zorder=2,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3, color=SLATE)


def _arrow(ax, p0, p1, color=SLATE, ls="-", lw=1.5, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>",
            mutation_scale=14,
            color=color,
            ls=ls,
            lw=lw,
            zorder=1,
        )
    )


# ---------------------------------------------------------------------------
def fig_expbias_bound() -> None:
    """Chained-generation error vs chunk index for contractive / neutral /
    amplifying conditionals: the closed-form rollout bound."""
    t = np.arange(0, 28)
    eps = 1.0

    def bound(L):
        if abs(L - 1.0) < 1e-9:
            return eps * t
        return eps * (L**t - 1.0) / (L - 1.0)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(t, bound(1.08), color=RED, lw=2.2, marker="o", ms=3,
            label=r"$\kappa=1.08$  (amplifying, $\kappa>1$): error grows geometrically")
    ax.plot(t, bound(1.0), color=AMBER, lw=2.2, ls="--",
            label=r"$\kappa=1$  (neutral): error grows linearly, $\varepsilon\, t$")
    ax.plot(t, bound(0.82), color=GREEN, lw=2.2, marker="s", ms=3,
            label=r"$\kappa=0.82$  (contractive, $\kappa<1$): error saturates at $\varepsilon/(1-\kappa)$")
    ax.axhline(eps / (1 - 0.82), color=GREEN, lw=0.8, ls=":", alpha=0.7)
    ax.text(0.5, eps / (1 - 0.82) + 0.3, r"saturation $\varepsilon/(1-\kappa)$",
            color=GREEN, fontsize=8.5)
    ax.set_xlabel("chunk index $t$ (number of chained generations)")
    ax.set_ylabel(r"prosody-state error  $W_2(q_t,\,p_t)\,/\,\varepsilon$")
    ax.set_ylim(0, 28)
    ax.set_title("Chained generation: keeping a fixed speaker anchor makes the\n"
                 r"conditional contractive ($\kappa<1$), bounding the drift")
    ax.legend(fontsize=8.6, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGDIR / "ptts_expbias_bound.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_prosody_pareto() -> None:
    """Intelligibility vs human preference: optimising a measurable reward
    (transcription accuracy) wins intelligibility and loses preference; a
    preference signal recovers it. Numbers from Shin et al., ICASSP 2026."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    # (CER %, ELO) — the two anchored, comparable systems from the source.
    grpo = (2.20, 753.7)
    dpo = (3.60, 1190.1)
    ax.scatter(*grpo, s=130, color=RED, zorder=3, edgecolor="k", lw=0.6)
    ax.scatter(*dpo, s=130, color=GREEN, zorder=3, edgecolor="k", lw=0.6)
    ax.annotate("reward = transcription accuracy (GRPO)\nbest CER 2.20%, worst preference (ELO 753.7)",
                grpo, textcoords="offset points", xytext=(14, -4), fontsize=8.6, color=RED)
    ax.annotate("iterative human-preference (DPO, ~200 pairs/round)\nbest preference (ELO 1190.1), CER still 3.60%",
                dpo, textcoords="offset points", xytext=(14, 6), fontsize=8.6, color=GREEN)
    _arrow(ax, (2.45, 800), (3.45, 1150), color=SLATE, lw=1.4, rad=-0.25)
    ax.text(2.0, 1010, "preference signal\nrecovers prosody",
            fontsize=8.8, color=SLATE, rotation=0)

    # The speaker-similarity reward: training diverged (no usable ELO).
    ax.text(4.6, 600,
            "naively adding a speaker-similarity\nreward: training diverged,\nCER blew up to 42.63%",
            fontsize=8.6, color=AMBER,
            bbox=dict(boxstyle="round,pad=0.3", fc="#fdf3e3", ec=AMBER, lw=1.0))

    ax.set_xlabel("character error rate  (%, lower = more intelligible)")
    ax.set_ylabel("human preference  (ELO, higher = better)")
    ax.set_xlim(1.5, 7.5)
    ax.set_ylim(550, 1300)
    ax.set_title("Style collapse is an objective problem: a verifiable reward\n"
                 "maximises intelligibility and minimises preference")
    fig.tight_layout()
    fig.savefig(FIGDIR / "ptts_prosody_pareto.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_collapse() -> None:
    """Regression to the conditional mean: the real per-context prosody
    distribution vs the single mean a squared-error model returns."""
    x = np.linspace(-4, 4, 600)

    def gauss(mu, sd):
        return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

    true = 0.55 * gauss(-1.6, 0.7) + 0.45 * gauss(1.7, 0.8)  # broad, bimodal
    collapsed = gauss(0.05, 0.45)  # contracted near the mean
    mean = float(np.sum(x * true) / np.sum(true))

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.fill_between(x, true, color=BLUE, alpha=0.20)
    ax.plot(x, true, color=BLUE, lw=2.2,
            label=r"real per-context prosody  $p(a\mid y)$  (a continuous range)")
    ax.plot(x, collapsed, color=RED, lw=2.2, ls="--",
            label="model after squared-error fine-tuning (contracted)")
    ax.axvline(mean, color=SLATE, lw=1.4, ls=":")
    ax.annotate(r"squared-error optimum $= \mathbb{E}[a\mid y]$" + "\n(a single value: the mean)",
                (mean, 0.16), textcoords="offset points", xytext=(12, 10),
                fontsize=9, color=SLATE,
                arrowprops=dict(arrowstyle="->", color=SLATE))
    ax.set_xlabel("a prosodic feature for one text (e.g. pitch register at the chunk)")
    ax.set_ylabel("density")
    ax.set_yticks([])
    ax.set_title("Why fine-tuning flattens delivery: the variation that is not\n"
                 "predictable from the text is averaged away")
    ax.legend(fontsize=8.8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGDIR / "ptts_collapse.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_architecture() -> None:
    """Block diagram of the chunk-conditioned generator and the inference
    feedback loop that creates exposure bias."""
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    _box(ax, 1.5, 5.2, 2.2, 0.7, "previous text $y_{t-1}$")
    _box(ax, 1.5, 4.2, 2.2, 0.7, "current text $y_t$")
    _box(ax, 1.5, 3.0, 2.2, 0.7, "previous audio $a_{t-1}$", fc="#fdeaea")
    _box(ax, 1.5, 1.8, 2.2, 0.7, "speaker anchor $r$\n(fixed reference clip)", fc="#eafaf1")

    _box(ax, 5.2, 3.5, 2.4, 1.6,
         "generator\n$p_\\theta(a_t \\mid y_t, y_{t-1},$\n$a_{t-1}, r)$",
         fc="#e7eef7", fs=10)
    _box(ax, 8.6, 3.5, 1.9, 0.9, "current audio\n$a_t$", fc="#fdeaea")

    for y in (5.2, 4.2, 3.0, 1.8):
        _arrow(ax, (2.6, y), (4.0, 3.5 + (y - 3.5) * 0.28))
    _arrow(ax, (6.4, 3.5), (7.65, 3.5))

    # inference feedback loop: a_t becomes next chunk's a_{t-1}
    _arrow(ax, (8.6, 3.95), (8.6, 5.55), color=RED, ls="--", lw=1.8)
    ax.add_patch(FancyArrowPatch((8.6, 5.55), (2.6, 3.0),
                 connectionstyle="arc3,rad=0.28", arrowstyle="-|>",
                 mutation_scale=14, color=RED, ls="--", lw=1.8, zorder=1))
    ax.text(5.3, 5.75, r"at inference, this chunk's own output $\hat a_t$ becomes the next "
            r"chunk's previous-audio input — the exposure-bias path",
            ha="center", fontsize=8.8, color=RED)
    ax.text(1.5, 0.9, "anchor $r$ stays in every chunk's conditioning\n"
            "(pulls each step back to the speaker — the contractive term)",
            ha="center", fontsize=8.2, color=GREEN)

    ax.set_title("The proposed chunk-conditioned generator", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "ptts_architecture.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_tf_fr_schedule() -> None:
    """The hybrid teacher-forced / free-running schedule: probability of
    feeding the model its own previous-chunk audio, by training epoch."""
    ep = np.linspace(0, 20, 400)
    pi = np.where(ep < 6, 0.0, np.minimum(0.5, 0.5 * (ep - 6) / 9))

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(ep, pi, color=BLUE, lw=2.4)
    ax.axvspan(0, 6, color=GREEN, alpha=0.10)
    ax.axvspan(6, 20, color=AMBER, alpha=0.10)
    ax.text(3.0, 0.45, "Stage 1\nteacher-forced\n(ground-truth\nprevious chunk)",
            ha="center", fontsize=9, color=GREEN)
    ax.text(14, 0.16, "Stage 2: mix in the model's own\nprevious-chunk audio (free-running),\n"
            "ramping the self-context probability", ha="center", fontsize=9, color=AMBER)
    ax.set_xlabel("training epoch")
    ax.set_ylabel(r"self-context probability  $\pi$")
    ax.set_ylim(-0.02, 0.62)
    ax.set_title("Hybrid training schedule: teach the model on its own outputs\n"
                 "before it must run on them (the speaker anchor is never replaced)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "ptts_tf_fr_schedule.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_frame_population() -> None:
    """One target per context (a degenerate positive set) vs the same target
    expanded into a population of feature-space frames."""
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(7.6, 3.6))
    rng = np.random.default_rng(0)

    axl.scatter([0.0], [0.0], s=160, color=RED, edgecolor="k", zorder=3)
    axl.set_xlim(-1, 1)
    axl.set_ylim(-1, 1)
    axl.set_title("one ground-truth chunk per context\n"
                  r"($n_+=1$): the positive set is a point", fontsize=9.5)
    axl.text(0, -0.6, "comparison-based training\ncollapses to squared error",
             ha="center", fontsize=8.6, color=RED)
    axl.set_xticks([])
    axl.set_yticks([])

    pts = rng.normal(0, 0.42, size=(700, 2))
    axr.scatter(pts[:, 0], pts[:, 1], s=6, color=GREEN, alpha=0.5)
    axr.set_xlim(-1.6, 1.6)
    axr.set_ylim(-1.6, 1.6)
    axr.set_title("same chunk as ~700 feature-space frames\n"
                  "(a 14 s chunk at 50 frames/s): a population", fontsize=9.5)
    axr.text(0, -1.25, "restores a real comparison signal\n"
             "(the speech-enhancement transplant)", ha="center", fontsize=8.6, color=GREEN)
    axr.set_xticks([])
    axr.set_yticks([])

    fig.suptitle("Dissolving the single-target degeneracy by scoring per frame "
                 "in a perceptual feature space", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "ptts_frame_population.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_compute() -> None:
    """Wall-clock per training path on a DGX Spark vs one cloud A100, log scale.
    Values from the report's worked compute model."""
    paths = [
        "from-scratch\nFM decoder",
        "VibeVoice-7B\nLoRA",
        "VibeVoice-1.5B\nfull tune",
        "CosyVoice2-0.5B\nchunk-cond.",
        "from-scratch\nAR codec LM",
    ]
    spark_h = [288, 18, 4.8, 4.2, 43]
    a100_h = [39, 2.4, 0.67, 0.57, 6]
    a100_cost = ["$47", "$6-8", "$1", "$1", "$7"]

    x = np.arange(len(paths))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.bar(x - w / 2, spark_h, w, color=AMBER, label="DGX Spark (derived, ~15 TFLOPS sustained)")
    b2 = ax.bar(x + w / 2, a100_h, w, color=BLUE, label="cloud A100 (~110 TFLOPS sustained)")
    ax.set_yscale("log")
    ax.set_ylabel("training wall-clock (hours, log scale)")
    ax.set_xticks(x)
    ax.set_xticklabels(paths, fontsize=8.6)
    ax.set_title("Every path is hours on one A100 and under $100 of credit;\n"
                 "the Spark runs them all, ~5-8x slower")
    for rect, c in zip(b2, a100_cost):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() * 1.15,
                c, ha="center", fontsize=8.2, color=BLUE)
    ax.legend(fontsize=8.8, loc="upper right")
    ax.set_ylim(0.3, 600)
    fig.tight_layout()
    fig.savefig(FIGDIR / "ptts_compute.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_decision_tree() -> None:
    """The ranked plan as a gated decision tree."""
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    _box(ax, 5, 9.3, 4.4, 0.8,
         "G0  listen to the already-generated\nprompt-tag probe (zero cost)", fc="#eafaf1", fs=9)
    _box(ax, 2.4, 7.4, 3.6, 1.1,
         "Path A  VibeVoice (1.5B / 7B)\nzero-shot, then per-speaker LoRA\n"
         "gate: similarity $\\geq 0.75$, flat drift to 45 min", fc="#e7eef7", fs=8.3)
    _box(ax, 7.4, 7.4, 3.6, 1.1,
         "Path B  chunk-conditioned\nCosyVoice2 + hybrid training\n+ preference stage", fc="#e7eef7", fs=8.3)
    _box(ax, 2.4, 4.9, 3.4, 0.9,
         "style still flat?\nadd iterative preference\n(~200 pairs/round)", fc="#fdf3e3", fs=8.3)
    _box(ax, 7.4, 4.9, 3.4, 0.9,
         "45-min stress test\n(stability + prosody range\nvs the real speaker)", fc="#fdf3e3", fs=8.3)
    _box(ax, 5, 2.6, 4.6, 1.0,
         "both fail their gates?\nPath C  from-scratch specialist decoder\n"
         "Path D  drifting-TTS (research, publishable)", fc="#f6e9ef", fs=8.3)
    _box(ax, 5, 0.7, 5.2, 0.7,
         "across all paths: script-layer style stays the primary driver", fc="#eee", fs=8.5)

    _arrow(ax, (4.1, 9.0), (2.6, 8.0))
    _arrow(ax, (5.9, 9.0), (7.2, 8.0))
    _arrow(ax, (2.4, 6.85), (2.4, 5.4))
    _arrow(ax, (7.4, 6.85), (7.4, 5.4))
    _arrow(ax, (2.6, 4.45), (4.2, 3.1), color=RED, ls="--")
    _arrow(ax, (7.2, 4.45), (5.8, 3.1), color=RED, ls="--")
    _arrow(ax, (5, 2.1), (5, 1.05))

    ax.set_title("Ranked plan with decision gates", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "ptts_decision_tree.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_expbias_bound()
    fig_prosody_pareto()
    fig_collapse()
    fig_architecture()
    fig_tf_fr_schedule()
    fig_frame_population()
    fig_compute()
    fig_decision_tree()
    print(f"wrote 8 figures to {FIGDIR}")
