import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


def plot(w, est, dest):
    colors = ["#384966", "#007E75", "#C45121"]
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "font.size": 10,
        }
    )

    def save(fig, name, title):
        fig.suptitle(
            f"{title}  ·  {len(w)} paired headlines", fontweight="bold", fontsize=13
        )
        for ext in ["pdf", "png"]:
            fig.savefig(dest / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    models = ["VADER", "FinBERT"]
    styles = ["neutral", "engagement"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for m, ax in zip(models, axes):
        for s, c in zip(["original"] + styles, colors):
            ax.ecdf(
                w[m][s],
                label=s,
                color=c,
                ls={"original": "-", "neutral": "--", "engagement": ":"}[s],
                lw=2,
            )
        ax.set(title=m, xlabel="Score", ylabel="Cumulative share", xlim=(-1, 1))
        ax.legend(frameon=False)
    save(fig, "distribution", "Sentiment distributions")
    labels = ["negative", "neutral", "positive"]
    tables = []
    for heat in (False, True):
        fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
        for i, m in enumerate(models):
            for j, s in enumerate(styles):
                ax = axes[i, j]
                ax.set(title=f"{m}  /  {s}", xlabel="Original", ylabel="Rewrite")
                if heat:
                    a = w[m + "_class"]
                    table = pd.crosstab(a[s], a.original).reindex(
                        index=labels, columns=labels, fill_value=0
                    )
                    tables.append(table.assign(model=m, style=s).rename_axis("rewrite"))
                    ax.imshow(table, cmap="Blues", vmin=0, vmax=len(w))
                    ax.set(
                        xticks=range(3),
                        yticks=range(3),
                        xticklabels=labels,
                        yticklabels=labels,
                    )
                    for (y, x), v in np.ndenumerate(table.values):
                        ax.text(
                            x,
                            y,
                            str(v),
                            ha="center",
                            va="center",
                            color="white" if v > len(w) * 0.5 else "#12263A",
                        )
                else:
                    ax.plot([-1, 1], [-1, 1], ls="--", color="#96A2AD")
                    ax.scatter(
                        w[m].original, w[m][s], alpha=0.48, s=15, color=colors[j + 1]
                    )
                    ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
        if heat:
            save(fig, "transitions", "Classification transitions in counts")
        else:
            save(fig, "scatter", "Paired sentiment scores")
    pd.concat(tables).to_csv(dest / "transitions.csv")
    for flip in (False, True):
        fig, axes = plt.subplots(
            1, 2, figsize=(9, 3.4), layout="constrained", sharex=flip
        )
        for ax, m in zip(axes, models):
            data = est[
                (est.model == m)
                & est.comparison.isin(styles)
                & (est.metric.eq("flip") == flip)
            ]
            for y, r in enumerate(data.itertuples()):
                c = colors[styles.index(r.comparison) + 1]
                ax.plot([r.low, r.high], [y, y], color=c, lw=3)
                ax.scatter(r.mean, y, color=c, s=50, edgecolor="white", zorder=3)
            ax.set(
                yticks=range(len(data)),
                yticklabels=[
                    f'{r.comparison} {"" if flip else r.metric}'
                    for r in data.itertuples()
                ],
                title=m,
                ylim=(-0.6, len(data) - 0.4),
                xlabel="Share changed" if flip else "Mean change in model units",
            )
            ax.axvline(0, color="#A5B3BC", ls="--", zorder=0)
            if flip:
                ax.xaxis.set_major_formatter(PercentFormatter(1, 1))
        save(
            fig,
            "flips" if flip else "effects",
            ("Class flips" if flip else "Score effects")
            + " with 95% bootstrap intervals",
        )


def matched_plot(root):
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    for folder, label, offset, color in [
        ("human", "AI-assisted human review (106)", 0.11, "#007E75"),
        ("joint", "Both screens (94)", -0.11, "#AC4920"),
    ]:
        d = pd.read_csv(root / folder / "matched.csv").dropna(subset=["holm"])
        y = np.arange(4)[::-1] + offset
        ax.hlines(y, 100 * d.low, 100 * d.high, color=color, lw=2)
        ax.scatter(100 * d["mean"], y, color=color, label=label, zorder=3)
    ax.set(
        yticks=np.arange(4)[::-1],
        yticklabels=[f"{r.model}  /  {r.comparison}" for r in d.itertuples()],
        xlabel="Paraphrase minus formatting flip rate (percentage points)",
        xlim=(0, 40),
        ylim=(-0.55, 3.55),
    )
    ax.set_title(
        "Extra label changes with paraphrasing", loc="left", fontweight="bold", pad=35
    )
    ax.legend(
        ncol=2, loc="lower left", bbox_to_anchor=(0, 1), frameon=False, fontsize=9
    )
    ax.grid(axis="x", alpha=0.2)
    for ext in ["png", "pdf"]:
        fig.savefig(root / f"matched.{ext}", dpi=300)
    plt.close(fig)
