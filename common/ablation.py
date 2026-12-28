"""Framework-level ablation support.

This module is the single source of truth for:
1. Which ablation variants are available.
2. Which variants are pure config overrides versus model / trainer flags.
3. How per-epoch MEC curves are saved and aggregated into paper figures.
"""
from __future__ import annotations

import csv
import glob
import os
from collections import defaultdict
from typing import Iterable


# ---------------------------------------------------------------------------
# Variant catalog: variant_key -> (figure label, {"sub.attr": value} overrides)
# Override paths are resolved against the top-level DEFAULT_CONFIG instance.
# Both nested paths (cfg.ppo.rl_algo, cfg.graph.node_order_mode, ...) and
# direct top-level attrs are supported.
#
# Architecture is NOT an ablation variant. The two decoders are run through
# two different entry points and compared only for diploid (K=2), as in the
# manuscript's decoder comparison:
#   flat / joint-input      -> run_diploid_rl.py --ablation full
#   equivariant / shared    -> run_polyploid_rl.py --num-hap 2 \
#                                 --ablation equivariant_mode_k2
# There is deliberately no ``--ablation equivariant_mode`` on the diploid
# entry (it would silently run the flat model under an equivariant label) and
# no flat-vs-equivariant comparison for K>=3.
# ---------------------------------------------------------------------------
DIPLOID_VARIANTS: dict[str, tuple[str, dict]] = {
    "full": ("Main (full model)", {}),
    "a2c": ("RL algo = A2C", {"ppo.rl_algo": "a2c"}),
    "reinforce": ("RL algo = REINFORCE", {"ppo.rl_algo": "reinforce"}),
    "order_random": ("Node order = random", {"graph.node_order_mode": "random"}),
    "order_degree": ("Node order = degree", {"graph.node_order_mode": "degree"}),
    "order_confidence": ("Node order = confidence", {"graph.node_order_mode": "confidence"}),
    "order_hybrid": ("Node order = hybrid", {"graph.node_order_mode": "hybrid"}),
    "no_temperature": ("w/o temperature schedule", {"temperature.enable_temperature": False}),
    "no_adaptive_entropy": ("w/o adaptive entropy boost", {"temperature.adaptive_boost_factor": 1.0}),
    "no_entropy_anneal": ("w/o entropy-coef anneal", {}),
}

POLYPLOID_VARIANTS: dict[str, tuple[str, dict]] = {
    "full": ("Main (full model)", {}),
    "a2c": ("RL algo = A2C", {"ppo.rl_algo": "a2c"}),
    "reinforce": ("RL algo = REINFORCE", {"ppo.rl_algo": "reinforce"}),
    "order_random": ("Node order = random", {"graph.node_order_mode": "random"}),
    "order_degree": ("Node order = degree", {"graph.node_order_mode": "degree"}),
    "order_confidence": ("Node order = confidence", {"graph.node_order_mode": "confidence"}),
    "order_hybrid": ("Node order = hybrid", {"graph.node_order_mode": "hybrid"}),
    "no_temperature": ("w/o temperature schedule", {"temperature.enable_temperature": False}),
    "no_adaptive_entropy": ("w/o adaptive entropy boost", {"temperature.adaptive_boost_factor": 1.0}),
    "no_entropy_anneal": ("w/o entropy-coef anneal", {}),
    "no_consensus_delta_reward": (
        "w/o consensus-delta reward",
        {"reward.consensus_delta_reward_coef": 0.0},
    ),
    "no_likelihood_reward": (
        "w/o likelihood reward",
        {"reward.likelihood_reward_coef": 0.0},
    ),
    "no_dosage_rewards": (
        "w/o dosage-guided rewards",
        {
            "reward.consensus_delta_reward_coef": 0.0,
            "reward.likelihood_reward_coef": 0.0,
        },
    ),
    # K=2 equivariant (shared-scoring) arm of the *diploid* decoder comparison
    # only. It is the same model as ``full`` here; the name exists so the CSV
    # label differs from the diploid flat/joint-input reference produced by
    # run_diploid_rl.py. Must be run with --num-hap 2 (the entry point rejects
    # any other ploidy); there is no flat-vs-equivariant comparison for K>=3.
    "equivariant_mode_k2": ("Equivariant encoder (K=2)", {}),
}

DIPLOID_GROUPS: dict[str, list[str]] = {
    "rl_algorithm": ["full", "a2c", "reinforce"],
    "node_order": [
        "full",
        "order_random",
        "order_degree",
        "order_confidence",
        "order_hybrid",
    ],
    "exploration": ["full", "no_temperature", "no_adaptive_entropy", "no_entropy_anneal"],
    # No "structure" group: the diploid decoder comparison pairs this entry's
    # ``full`` reference with the polyploid entry's ``equivariant_mode_k2`` run.
}

POLYPLOID_GROUPS: dict[str, list[str]] = {
    "rl_algorithm": ["full", "a2c", "reinforce"],
    "node_order": [
        "full",
        "order_random",
        "order_degree",
        "order_confidence",
        "order_hybrid",
    ],
    "exploration": ["full", "no_temperature", "no_adaptive_entropy", "no_entropy_anneal"],
    "reward": [
        "full",
        "no_consensus_delta_reward",
        "no_likelihood_reward",
        "no_dosage_rewards",
    ],
    "structure": ["full", "equivariant_mode_k2"],
}

# Variants that only rewrite reward coefficients. They must run with the
# literal configured coefficients at every ploidy, including K>10: the
# main-model policy that zeroes the likelihood term for K>10 is itself derived
# from this ablation, so applying it here would make
# ``no_consensus_delta_reward`` identical to ``no_dosage_rewards`` and the four
# columns of the reward-ablation table would stop being comparable.
REWARD_ABLATIONS: frozenset[str] = frozenset(
    {
        "full",
        "no_consensus_delta_reward",
        "no_likelihood_reward",
        "no_dosage_rewards",
    }
)


def variant_choices(branch: str) -> list[str]:
    return list((DIPLOID_VARIANTS if branch == "diploid" else POLYPLOID_VARIANTS).keys())


def variant_groups(branch: str) -> dict[str, list[str]]:
    return DIPLOID_GROUPS if branch == "diploid" else POLYPLOID_GROUPS


def apply_ablation(cfg, variant: str, branch: str) -> str:
    """Mutate ``cfg`` in place for the given ablation variant; return its label.

    ``cfg`` is the top-level config instance (DEFAULT_CONFIG-shaped) with
    sub-configs such as ``ppo``/``graph``/``reward``/``temperature``. Only the
    targeted module is changed; everything else stays at its default so the
    ablation isolates one variable.
    """
    table = DIPLOID_VARIANTS if branch == "diploid" else POLYPLOID_VARIANTS
    if variant not in table:
        raise ValueError(
            f"Unknown ablation variant '{variant}' for {branch}. "
            f"Choices: {sorted(table)}"
        )
    label, overrides = table[variant]
    for path, val in overrides.items():
        if "." in path:
            sub, attr = path.split(".", 1)
            target = getattr(cfg, sub)
        else:
            target = cfg
            attr = path
        if not hasattr(target, attr):
            raise AttributeError(f"config has no '{path}' to ablate '{variant}'")
        setattr(target, attr, val)
    if variant == "no_entropy_anneal":
        cfg.ppo.entropy_coef_end = cfg.ppo.entropy_coef
    return label


def ablation_model_flags(variant: str | None, branch: str) -> dict:
    """Deprecated shim, kept only so old command lines fail loudly instead of
    silently mislabelling a run.

    Architecture is no longer selectable through ``--ablation``: the flat
    decoder is reached via ``run_diploid_rl.py`` and the equivariant decoder via
    ``run_polyploid_rl.py`` (``--num-hap 2 --ablation equivariant_mode_k2`` for
    the diploid K=2 comparison). Both retired variants raise here.
    """
    if variant in ("equivariant_mode", "flat_mode"):
        raise ValueError(
            f"--ablation {variant} has been removed: architecture is selected by the "
            "entry point, not by --ablation. Use `run_diploid_rl.py --ablation full` "
            "for the flat/joint-input decoder and "
            "`run_polyploid_rl.py --num-hap 2 --ablation equivariant_mode_k2` for the "
            "shared-scoring K=2 decoder."
        )
    return {"make_models": {}, "make_instances": {}, "train_cfg": {}}


# ---------------------------------------------------------------------------
# Per-epoch MEC-curve persistence
# ---------------------------------------------------------------------------
_CSV_FIELDS = ["variant", "label", "seed", "instance", "epoch", "mec_epoch", "mec_best"]


def write_mec_curve_csv(
    path: str,
    rows: Iterable[tuple[str, int, float, float]],
    *,
    variant: str,
    label: str,
    seed: int,
) -> None:
    """Persist (instance, epoch, mec_epoch, mec_best) rows, tagged with the
    variant/seed so a directory of CSVs can be aggregated later."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(_CSV_FIELDS)
        for inst, epoch, mec_epoch, mec_best in rows:
            w.writerow([variant, label, seed, inst, epoch, f"{mec_epoch:.6f}", f"{mec_best:.6f}"])


def _read_csv(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _epoch_mean_std(records: list[dict], value: str) -> tuple[list[int], list[float], list[float]]:
    """Aggregate value-by-epoch across all records (seeds x instances)."""
    by_epoch: dict[int, list[float]] = defaultdict(list)
    for r in records:
        by_epoch[int(r["epoch"])].append(float(r[value]))
    import numpy as np
    epochs = sorted(by_epoch)
    mean = [float(np.mean(by_epoch[e])) for e in epochs]
    std = [float(np.std(by_epoch[e])) for e in epochs]
    return epochs, mean, std


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_single_run(csv_path: str, out_path: str, title: str, value: str = "mec_epoch") -> None:
    """One run's MEC-vs-epoch curve (averaged across instances if several).

    Publication-quality settings:
    - DPI: 300 for print quality
    - Font: Times New Roman for academic papers
    - Vector PDF for scalability
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Publication-quality settings
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'pdf.fonttype': 42,  # TrueType fonts in PDF
        'ps.fonttype': 42,
    })

    records = _read_csv(csv_path)
    epochs, mean, std = _epoch_mean_std(records, value)
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.plot(epochs, mean, lw=2.0, color="#1f6feb")
    if any(s > 0 for s in std):
        import numpy as np
        m, s = np.asarray(mean), np.asarray(std)
        ax.fill_between(epochs, m - s, m + s, alpha=0.2, color="#1f6feb", linewidth=0)
    ax.set_xlabel("Epoch", fontweight='bold')
    ax.set_ylabel("MEC", fontweight='bold')
    ax.set_title(title, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    fig.savefig(os.path.splitext(out_path)[0] + ".pdf", bbox_inches='tight')
    plt.close(fig)


_PALETTE = ["#1f6feb", "#d1242f", "#1a7f37", "#9a6700", "#8250df", "#bf3989", "#656d76"]


def _collect_csvs(parent_dirs) -> list[str]:
    """Glob mec_curve.csv recursively under one dir or a list of dirs."""
    if isinstance(parent_dirs, (str, os.PathLike)):
        parent_dirs = [parent_dirs]
    csvs: list[str] = []
    for d in parent_dirs:
        csvs.extend(glob.glob(os.path.join(d, "**", "mec_curve.csv"), recursive=True))
    return sorted(set(csvs))


def plot_comparison(
    parent_dirs,
    out_path: str,
    *,
    value: str = "mec_epoch",
    title: str = "Ablation: MEC vs epoch",
) -> str:
    """Aggregate every ``mec_curve.csv`` under ``parent_dirs`` (one dir or a list
    of dirs) by variant and overlay mean +/- std (over seeds x instances) curves,
    one per variant. The full/main variant, if present, is drawn first.

    Publication-quality comparison figure with:
    - High DPI (300) for print
    - Professional color palette
    - LaTeX-compatible fonts
    - Vector PDF output
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Publication-quality settings
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 9,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })

    csvs = _collect_csvs(parent_dirs)
    if not csvs:
        raise FileNotFoundError(f"no mec_curve.csv found under {parent_dirs}")

    by_variant: dict[str, list[dict]] = defaultdict(list)
    labels: dict[str, str] = {}
    seeds: dict[str, set] = defaultdict(set)
    for path in csvs:
        for r in _read_csv(path):
            by_variant[r["variant"]].append(r)
            labels[r["variant"]] = r["label"]
            seeds[r["variant"]].add(r["seed"])

    order = sorted(by_variant, key=lambda v: (v != "full", v))
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for i, variant in enumerate(order):
        epochs, mean, std = _epoch_mean_std(by_variant[variant], value)
        color = _PALETTE[i % len(_PALETTE)]
        legend = labels[variant]
        ax.plot(epochs, mean, lw=2.0, color=color, label=legend, marker='', markersize=0)
        import numpy as np
        m, s = np.asarray(mean), np.asarray(std)
        if np.any(s > 0):
            ax.fill_between(epochs, m - s, m + s, alpha=0.18, color=color, linewidth=0)
    ax.set_xlabel("Epoch", fontweight='bold')
    ax.set_ylabel("MEC", fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=True, fancybox=False, shadow=False, edgecolor='black',
              loc='best', ncol=1 if len(order) <= 5 else 2)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    fig.savefig(os.path.splitext(out_path)[0] + ".pdf", bbox_inches='tight')
    plt.close(fig)
    return out_path


def final_mec_table(parent_dirs, target_mec: float = 0.0) -> list[dict]:
    """Summary rows: per variant, final MEC (last row's mec_best) with median/range,
    plus convergence efficiency (epochs to reach target_mec if successful).

    Returns one row per variant with:
    - mec_median, mec_min, mec_max: final mec_best statistics
    - mec_mean, mec_std: mean ± sample std of final mec_best
    - success_rate: fraction of seeds reaching target_mec
    - mean_epochs, median_epochs, std_epochs: convergence time for successful seeds
    - individual_seeds: list of final mec_best per seed
    """
    import numpy as np
    csvs = _collect_csvs(parent_dirs)
    per_variant_finals: dict[str, list[float]] = defaultdict(list)
    per_variant_epochs: dict[str, list[int | None]] = defaultdict(list)  # None if failed
    labels: dict[str, str] = {}

    for path in csvs:
        recs = _read_csv(path)
        if not recs:
            continue
        labels.update({r["variant"]: r["label"] for r in recs})

        # group by (variant, seed, instance)
        groups: dict[tuple, list[tuple[int, float]]] = defaultdict(list)
        for r in recs:
            key = (r["variant"], r["seed"], r["instance"])
            groups[key].append((int(r["epoch"]), float(r["mec_best"])))

        for (variant, seed, inst), seq in groups.items():
            seq.sort()
            # Final MEC = mec_best at last epoch
            final_mec = seq[-1][1]
            per_variant_finals[variant].append(final_mec)

            # Epochs to reach target_mec (first epoch where mec_best <= target)
            hit_epoch = next((e for e, mb in seq if mb <= target_mec), None)
            per_variant_epochs[variant].append(hit_epoch)

    full_median = float(np.median(per_variant_finals["full"])) if "full" in per_variant_finals else None
    rows = []
    for variant in sorted(per_variant_finals, key=lambda v: (v != "full", v)):
        vals = np.asarray(per_variant_finals[variant])
        epochs = per_variant_epochs[variant]
        successes = [e for e in epochs if e is not None]

        n = int(vals.size)
        mec_mean = float(vals.mean())
        mec_std = float(vals.std(ddof=1)) if n > 1 else 0.0
        mec_median = float(np.median(vals))
        mec_min = float(vals.min())
        mec_max = float(vals.max())

        success_rate = len(successes) / len(epochs) if epochs else 0.0
        if successes:
            mean_epochs = float(np.mean(successes))
            median_epochs = float(np.median(successes))
            std_epochs = float(np.std(successes, ddof=1)) if len(successes) > 1 else 0.0
        else:
            mean_epochs = median_epochs = std_epochs = float('inf')

        row = {
            "variant": variant,
            "label": labels.get(variant, variant),
            "mec_median": mec_median,
            "mec_min": mec_min,
            "mec_max": mec_max,
            "mec_mean": mec_mean,
            "mec_std": mec_std,
            "n": n,
            "success_rate": success_rate,
            "n_success": len(successes),
            "n_total": len(epochs),
            "mean_epochs": mean_epochs,
            "median_epochs": median_epochs,
            "std_epochs": std_epochs,
            "individual_seeds": [float(v) for v in vals],
        }
        if full_median is not None:
            row["delta_vs_full"] = mec_median - full_median
        rows.append(row)
    return rows


def _main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="Aggregate Pshaplo ablation MEC curves into a comparison figure.")
    p.add_argument("parent_dirs", nargs="+", help="one or more dirs containing */mec_curve.csv (recursive); pass the full dir + a group dir to reuse one full run across figures")
    p.add_argument("--out", default=None, help="output figure path (default <first-dir>/ablation_mec.png)")
    p.add_argument("--value", default="mec_epoch", choices=["mec_epoch", "mec_best"])
    p.add_argument("--title", default="Ablation: MEC vs epoch")
    p.add_argument("--target-mec", type=float, default=0.0, help="target MEC for convergence analysis")
    args = p.parse_args()
    out = args.out or os.path.join(args.parent_dirs[0], "ablation_mec.png")
    path = plot_comparison(args.parent_dirs, out, value=args.value, title=args.title)
    print(f"[ablation] comparison figure -> {path}")

    rows = final_mec_table(args.parent_dirs, target_mec=args.target_mec)
    print("[ablation] Final MEC and Convergence Efficiency:")
    print(f"{'Variant':<32} {'Median [Min,Max]':<20} {'Mean±Std':<15} {'Success':<12} {'Epochs (mean±std)':<20}")
    print("-" * 100)
    for row in rows:
        label = row['label']
        median_range = f"{row['mec_median']:.0f} [{row['mec_min']:.0f},{row['mec_max']:.0f}]"
        mean_std = f"{row['mec_mean']:.2f}±{row['mec_std']:.2f}"
        success = f"{row['n_success']}/{row['n_total']}"
        if row['success_rate'] > 0:
            epochs_str = f"{row['mean_epochs']:.0f}±{row['std_epochs']:.0f}"
        else:
            epochs_str = "—"
        print(f"{label:<32} {median_range:<20} {mean_std:<15} {success:<12} {epochs_str:<20}")

    # Save the summary next to the figure: CSV (for the paper table) + TXT (readable).
    base = os.path.splitext(out)[0]
    csv_path, txt_path = base + "_summary.csv", base + "_summary.txt"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "variant", "label", "mec_median", "mec_min", "mec_max",
            "mec_mean", "mec_std", "n", "success_rate", "n_success", "n_total",
            "mean_epochs", "median_epochs", "std_epochs", "delta_vs_full"
        ])
        for r in rows:
            w.writerow([
                r["variant"], r["label"],
                f"{r['mec_median']:.2f}", f"{r['mec_min']:.2f}", f"{r['mec_max']:.2f}",
                f"{r['mec_mean']:.2f}", f"{r['mec_std']:.2f}", r["n"],
                f"{r['success_rate']:.2f}", r["n_success"], r["n_total"],
                f"{r['mean_epochs']:.2f}" if r['mean_epochs'] != float('inf') else "inf",
                f"{r['median_epochs']:.2f}" if r['median_epochs'] != float('inf') else "inf",
                f"{r['std_epochs']:.2f}" if r['std_epochs'] != float('inf') else "inf",
                f"{r.get('delta_vs_full', 0.0):+.2f}"
            ])
    with open(txt_path, "w") as f:
        f.write(f"{args.title}\n")
        f.write(f"Final MEC and Convergence Efficiency (target MEC={args.target_mec}):\n\n")
        f.write(f"{'Variant':<32} {'Median [Min,Max]':<20} {'Mean±Std':<15} {'Success':<12} {'Epochs (mean±std)':<20}\n")
        f.write("-" * 100 + "\n")
        for r in rows:
            label = r['label']
            median_range = f"{r['mec_median']:.0f} [{r['mec_min']:.0f},{r['mec_max']:.0f}]"
            mean_std = f"{r['mec_mean']:.2f}±{r['mec_std']:.2f}"
            success = f"{r['n_success']}/{r['n_total']}"
            if r['success_rate'] > 0:
                epochs_str = f"{r['mean_epochs']:.0f}±{r['std_epochs']:.0f}"
            else:
                epochs_str = "—"
            f.write(f"{label:<32} {median_range:<20} {mean_std:<15} {success:<12} {epochs_str:<20}\n")
        f.write("\nNote: Final MEC = mec_best at last epoch for each seed.\n")
        f.write("      Success = fraction reaching target MEC.\n")
        f.write("      Epochs = mean epochs to reach target (for successful seeds only).\n")
    print(f"[ablation] summary saved -> {csv_path}  and  {txt_path}")


if __name__ == "__main__":
    _main()
