import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def title(ctx, df, label):
    return f"{ctx.cfg['model']['model_id'].split('/')[-1]} | {label} | {','.join(sorted(df.split.unique()))} | {df.group_id.nunique()} groups"


def heatmap(ax, frame):
    maxabs = max(np.nanmax(np.abs(frame.values)), 1e-6)
    image = ax.imshow(frame.values, aspect="auto", cmap="RdBu_r", vmin=-maxabs, vmax=maxabs)
    ax.set_xticks(range(len(frame.columns)), frame.columns, rotation=60, ha="right", fontsize=8)
    if len(frame.index) < 40:
        ax.set_yticks(range(len(frame)), frame.index, fontsize=8)
    ax.figure.colorbar(image, ax=ax, shrink=0.75)


def curves(ctx, df, contrasts, probe, out):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    post = df[df.component == "post"]
    for match, part in post.groupby("consistent"):
        grouped = part.groupby(["template_id", "layer"]).gt_score.mean().unstack()
        means = grouped.mean()
        rng = np.random.default_rng(ctx.cfg["seed"])
        bounds = np.quantile(
            rng.choice(grouped.values, size=(ctx.limits["bootstrap"], len(grouped)), axis=0).mean(
                1
            ),
            [0.025, 0.975],
            axis=0,
        )
        ax[0, 0].plot(means.index, means, label="consistent" if match else "conflict")
        ax[0, 0].fill_between(means.index, *bounds, alpha=0.15)
    ax[0, 0].legend()
    ax[0, 0].set_title("GT vs alternative / template bootstrap 95%")
    contrasts.groupby("layer")[["beta_V", "beta_P", "gamma"]].mean().plot(ax=ax[0, 1])
    heatmap(ax[1, 0], post.pivot(index="sample_id", columns="layer", values="gt_score"))
    ax[1, 0].set_title("GT score by sample and decoder layer")
    probe.pivot(index="site", columns="control", values="heldout").plot.bar(
        ax=ax[1, 1], rot=0, ylim=(0, 1.05)
    )
    ax[1, 1].set_title("Linear probe / heldout accuracy")
    fig.suptitle(title(ctx, df, "teacher-forced lens"))
    fig.savefig(out / "layer_curves.png", dpi=140)
    plt.close(fig)


def maps(ctx, df, path, index, column, label):
    factors = list(df.factor.unique())
    fig, axes = plt.subplots(
        len(factors), 1, figsize=(11, len(factors) * 2.8), squeeze=False, layout="constrained"
    )
    for ax, factor in zip(axes[:, 0], factors):
        data = df[df.factor == factor]
        heatmap(ax, data.pivot_table(index=index, columns=column, values="aligned_effect"))
        ax.set_title(f"{factor} / {index} by {column}")
    fig.suptitle(title(ctx, df, label))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def circuit(ctx, edges, df, out):
    fig, ax = plt.subplots(figsize=(10, max(3, 0.55 * len(edges) + 1)), layout="constrained")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(edges) - 0.3)
    ax.axis("off")
    for y, row in enumerate(edges):
        color = "#14698a" if row["factor"] == "visual" else "#843e82"
        for x, name in [(0.12, "sender"), (0.88, "receiver")]:
            ax.text(
                x,
                y,
                row[name],
                ha="center",
                va="center",
                color=color,
                bbox=dict(boxstyle="round,pad=.4", fc="white", ec=color),
            )
        ax.annotate(
            "",
            (0.8, y),
            (0.2, y),
            arrowprops=dict(arrowstyle="->", color=color, linestyle="dashed"),
        )
        label = "ME" if row["method"] == "receiver_mediation" else "edge"
        ax.text(
            0.5,
            y + 0.08,
            f"{row['factor']} / {label} = {row['mean']:+.3f}",
            ha="center",
            color=color,
        )
    ax.set_title(title(ctx, df, "candidate paths / signed logit shifts"))
    fig.savefig(out / "circuit.svg")
    plt.close(fig)
