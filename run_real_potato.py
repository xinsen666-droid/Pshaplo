"""
Pshaplo real tetraploid-potato experiment (MEC-comparable to XHap/DeepHapNet).

Hard-wired to 10 soltub20k regions; SWER is disabled because real data
has no ground-truth haplotypes.  MEC is recomputed via ``_fair_mec()`` to
ensure baseline-comparable numbers.

Usage:
    python run_real_potato.py
    python run_real_potato.py --ploidy 4
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse

import numpy as np
import torch

from common import (
    NODE_ORDER_MODES,
    MEC,
    MECEvaluator,
    load_snv_matrix,
    snv_to_haplotype_matrix,
    apply_seed_and_runtime,
    get_device,
    save_experiment_results_txt,
    str2bool,
    validate_args,
)
from common.ablation import (
    REWARD_ABLATIONS,
    apply_ablation,
    plot_single_run,
    variant_choices,
    write_mec_curve_csv,
)
from polyploid_rl.config import DEFAULT_CONFIG as POLY_DEFAULT
from polyploid_rl.polyploid_graph_builder import build_polyploid_read_graph
from polyploid_rl.polyploid_ppo import PPOConfig as PolyPPOConfig
from polyploid_rl.polyploid_trainer import (
    PolyploidRLTrainer,
    TrainConfig as PolyTrainerConfig,
    make_instances,
    make_models,
)

# Default data root — override with --data-dir at the command line.
_DEFAULT_DATA_ROOT: Path = Path(POLY_DEFAULT.data.data_root)

# The 10 real tetraploid potato regions (same dataset XHap/DeepHapNet use).
DEFAULT_REGIONS: list[str] = [f"soltub20k_region{i}" for i in range(1, 11)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pshaplo real tetraploid-potato experiment (MEC-comparable to XHap/DeepHapNet).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ploidy", type=int, default=POLY_DEFAULT.num_hap,
                   help="Ploidy of organism (default: 4 for tetraploid potato)")
    p.add_argument("--regions", type=str, nargs="*", default=None,
                   help="Region names to run (default: all 10 soltub20k_region*)")
    p.add_argument("--algo-runs", type=int, default=5,
                   help="Runs per region; best (lowest) MEC is reported (like XHap/DeepHapNet). Default: 5")
    p.add_argument("--epochs", type=int, default=POLY_DEFAULT.epochs,
                   help="Number of training epochs")
    p.add_argument("--device", type=str, default=POLY_DEFAULT.device,
                   help="Device (e.g. cuda, cuda:0, cpu)")
    p.add_argument("--set_seed", type=str2bool, nargs="?", const=True, default=None,
                   help="Reproducibility switch. Use `--set_seed` or `--set_seed True` to "
                        "fix the seed (also disables TF32, enables deterministic algos). "
                        "Default OFF: random init + TF32 ON for speed (NOT reproducible).")
    p.add_argument("--seed", type=int, default=None,
                   help="Random seed. Overrides the config default. "
                        "Only effective when --set_seed is also enabled.")
    p.add_argument("--ablation", type=str, default=None, choices=variant_choices("polyploid"),
                   help="Ablation variant. Disables ILS and records the MEC curve. "
                        "Omit for a normal run.")
    p.add_argument("--no-likelihood-reward", action="store_true",
                   help="Zero the likelihood reward coefficient only. Unlike --ablation "
                        "no_likelihood_reward, ILS stays at its config default (ON).")
    p.add_argument("--node-order-mode", type=str, default="degree",
                   choices=sorted(NODE_ORDER_MODES),
                   help="Read access order mode: random, degree, hybrid, confidence. "
                        "Default: degree")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Output directory for results. Default: outputs_real_potato")
    p.add_argument("--data-dir", type=str, default=str(_DEFAULT_DATA_ROOT),
                   help="Root directory holding soltub20k_region*/ dataset dirs "
                        "(each subdir must contain <region>_SNV_matrix.txt)")
    return p.parse_args()


def _build_train_cfg(cfg, device, num_hap, run_out: Path) -> PolyTrainerConfig:
    """Build the trainer config from config defaults, except SWER is disabled
    (real data has no ground-truth haplotypes)."""
    return PolyTrainerConfig(
        device=str(device),
        num_hap=num_hap,
        epochs=cfg.epochs,
        node_order_mode=cfg.graph.node_order_mode,
        degree_first_prob=cfg.graph.degree_first_prob,
        local_corr_reward_coef=cfg.reward.local_corr_reward_coef,
        consensus_delta_reward_coef=cfg.reward.consensus_delta_reward_coef,
        likelihood_reward_coef=cfg.reward.likelihood_reward_coef,
        ambiguity_temperature=cfg.reward.ambiguity_temperature,
        ils_local_passes=cfg.ils.local_passes,
        ils_tabu_epochs=cfg.ils.local_tabu_epochs,
        ils_kick_ratio=cfg.ils.kick_ratio,
        ils_max_iters=cfg.ils.ils_max_iters,
        enable_ils=cfg.ils.enable_ils,
        enable_temperature=cfg.temperature.enable_temperature,
        temperature_start=cfg.temperature.temperature_start,
        temperature_end=cfg.temperature.temperature_end,
        adaptive_boost_factor=cfg.temperature.adaptive_boost_factor,
        adaptive_entropy_threshold=cfg.temperature.adaptive_entropy_threshold,
        use_torch_compile=cfg.use_torch_compile,
        output_dir=str(run_out),
        profiler_interval=20,
        record_mec_curve=bool(getattr(cfg, "_ablation", None)),
        **getattr(cfg, "_train_flags", {}),
    )


def _fair_mec(snv_path: Path, best_labels: np.ndarray, num_hap: int) -> tuple[int, tuple[int, int]]:
    """Recompute MEC using the *exact* XHap/DeepHapNet preprocessing, so the
    reported number is provably on the same footing as the baselines.

    Steps copied verbatim from XHap run_expt_real / DeepHapNet main_real:
        SNV_matrix = np.loadtxt(path, dtype=int)
        SNV_matrix = SNV_matrix[np.sum(SNV_matrix != 0, axis=1) > 1]
    then reconstruct haplotypes (majority base) and score MEC.
    """
    SNV_matrix = load_snv_matrix(snv_path)  # handles dense and sparse formats
    SNV_matrix = SNV_matrix[np.sum(SNV_matrix != 0, axis=1) > 1]
    if SNV_matrix.shape[0] != best_labels.shape[0]:
        raise ValueError(
            f"Read-count mismatch for fair MEC: filtered SNV has "
            f"{SNV_matrix.shape[0]} reads but pshaplo produced {best_labels.shape[0]} labels. "
            "Filtering must be identical (cover>1) for a fair comparison."
        )
    hap_matrix = snv_to_haplotype_matrix(SNV_matrix, best_labels, num_hap)
    return int(MEC(SNV_matrix, hap_matrix)), SNV_matrix.shape


def run_region(region: str, args, cfg, device, data_root: Path) -> tuple[float, int]:
    """Train pshaplo on one region for `algo_runs` runs; return (best_mec, n_snps)."""
    snv_path = data_root / region / f"{region}_SNV_matrix.txt"
    if not snv_path.exists():
        raise FileNotFoundError(f"SNV matrix not found: {snv_path}")

    output_root = Path(args.output_dir).expanduser().resolve()
    evaluator = MECEvaluator(num_hap=args.ploidy)

    # Graph and GraphInstance (including hand-crafted features) are built
    # once and reused across algo-runs. Each run creates a new model.
    graph = build_polyploid_read_graph(
        snv_path,
        num_hap=args.ploidy,
        min_overlap=cfg.data.min_overlap,
        corr_threshold=cfg.data.corr_threshold,
        min_read_covered_snps=cfg.data.min_read_covered_snps,
        estimated_error_min=cfg.reward.estimated_error_min,
        estimated_error_max=cfg.reward.estimated_error_max,
        estimated_error_default=cfg.reward.estimated_error_default,
    )
    print(
        f"[Graph] {region}: reads={graph.snv_matrix.shape[0]}, "
        f"snps={graph.snv_matrix.shape[1]}, edges={int(graph.adjacency.sum() // 2)}"
    )

    print(f"[Init] Building instances for {region} with node_order_mode={cfg.graph.node_order_mode}")
    instances = make_instances(
        [(region, str(snv_path), graph)],
        device=device,
        num_hap=args.ploidy,
    )

    best_mec_overall = float("inf")
    best_nsnp = 0
    for run_idx in range(args.algo_runs):
        # Per-run seed offset for reproducibility across runs.
        apply_seed_and_runtime(args.set_seed, cfg.seed + run_idx, verbose=False)

        actor, critic = make_models(
            num_hap=args.ploidy,
            embed_dim=cfg.embed.embed_dim,
            hidden_dim=cfg.embed.hidden_dim,
            n_nodes=graph.snv_matrix.shape[0],
        )
        ppo_cfg = PolyPPOConfig(
            gamma=cfg.ppo.gamma,
            gae_lambda=cfg.ppo.gae_lambda,
            clip_ratio=cfg.ppo.clip_ratio,
            entropy_coef=cfg.ppo.entropy_coef,
            entropy_coef_end=cfg.ppo.entropy_coef_end,
            value_coef=cfg.ppo.value_coef,
            actor_lr=cfg.ppo.actor_lr,
            critic_lr=cfg.ppo.critic_lr,
            critic_huber_beta=cfg.ppo.critic_huber_beta,
            max_grad_norm=cfg.ppo.max_grad_norm,
            ppo_epochs=cfg.ppo.ppo_epochs,
            rl_algo=cfg.ppo.rl_algo,
        )
        run_out = output_root / region / f"run_{run_idx + 1:02d}"
        train_cfg = _build_train_cfg(cfg, device, args.ploidy, run_out)

        print(f"[Run {run_idx + 1}/{args.algo_runs}] region={region}")
        trainer = PolyploidRLTrainer(
            instances=instances,
            actor=actor,
            critic=critic,
            ppo_cfg=ppo_cfg,
            train_cfg=train_cfg,
            evaluator=evaluator,
        )
        summary = trainer.train()
        if getattr(cfg, "_ablation", None):
            abl_dir = (
                output_root / "ablation" / cfg._ablation
                / f"seed{cfg.seed}" / f"{region}_run{run_idx + 1:02d}"
            )
            csv_path = abl_dir / "mec_curve.csv"
            write_mec_curve_csv(
                str(csv_path), trainer.mec_curve_rows,
                variant=cfg._ablation, label=cfg._ablation_label, seed=cfg.seed,
            )
            plot_single_run(
                str(csv_path), str(abl_dir / "mec_curve.png"),
                title=f"{cfg._ablation_label} (K={args.ploidy}, seed {cfg.seed})",
            )
            print(f"[Ablation] MEC curve -> {csv_path}")
        trainer_mec = float(summary["best_mec_mean"])

        # Independent, baseline-identical MEC recomputation (fairness check).
        inst = trainer.instances[0]
        if inst.best_labels is not None:
            fair_mec, (n_reads, n_snps) = _fair_mec(snv_path, inst.best_labels, args.ploidy)
            best_nsnp = n_snps
            if int(fair_mec) != int(round(trainer_mec)):
                print(
                    f"[Warn] trainer MEC={trainer_mec:.1f} vs fair-recompute MEC={fair_mec} "
                    "differ — using fair-recompute value for reporting."
                )
            run_mec = float(fair_mec)
        else:
            run_mec = trainer_mec

        print(f"[Result] {region} run {run_idx + 1:02d}: MEC={run_mec:.1f}")
        if run_mec < best_mec_overall:
            best_mec_overall = run_mec

    return best_mec_overall, best_nsnp


def main() -> None:
    args = parse_args()
    cfg = copy.deepcopy(POLY_DEFAULT)

    # Apply defaults for parameters not in DEFAULT_CONFIG
    if args.algo_runs is None:
        args.algo_runs = 5
    if args.set_seed is None:
        args.set_seed = False
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1.")
    cfg.epochs = args.epochs
    if args.output_dir is None:
        args.output_dir = "outputs_real_potato"

    # Apply node order mode from command line
    cfg.graph.node_order_mode = args.node_order_mode
    if args.seed is not None:
        cfg.seed = args.seed

    cfg._ablation = args.ablation
    cfg._ablation_label = None
    cfg._train_flags = {}
    if args.ablation and args.no_likelihood_reward:
        raise ValueError("--no-likelihood-reward cannot be combined with --ablation.")
    if args.no_likelihood_reward:
        # Same reward override as the ablation variant, but ILS is left on and
        # the MEC curve is not recorded, so this is not an ablation run.
        apply_ablation(cfg, "no_likelihood_reward", "polyploid")
        print(f"[Init] no_likelihood_reward channel: likelihood_reward_coef="
              f"{cfg.reward.likelihood_reward_coef}  ILS={'ON' if cfg.ils.enable_ils else 'OFF'}")
    if args.ablation:
        cfg._ablation_label = apply_ablation(cfg, args.ablation, "polyploid")
        cfg.ils.enable_ils = False
        # Reward-ablation variants keep the literal coefficients at every
        # ploidy, so they must not inherit the main-model K>10 policy that
        # zeroes the likelihood term inside the trainer.
        if args.ablation in REWARD_ABLATIONS:
            cfg._train_flags = {"auto_zero_likelihood_above_k": False}
        print(f"[Ablation] variant={args.ablation}  ({cfg._ablation_label})  "
              f"rl_algo={cfg.ppo.rl_algo}  ILS=OFF  "
              f"K>10 likelihood rule="
              f"{'OFF (reward coefficients kept literal)' if args.ablation in REWARD_ABLATIONS else 'ON'}")

    regions = args.regions if args.regions else DEFAULT_REGIONS

    validate_args({
        "num_hap": args.ploidy,
        "critic_huber_beta": cfg.ppo.critic_huber_beta,
        "degree_first_prob": cfg.graph.degree_first_prob,
        "node_order_mode": cfg.graph.node_order_mode,
        "valid_node_order_modes": NODE_ORDER_MODES,
    })
    if args.algo_runs < 1:
        raise ValueError("--algo-runs must be >= 1.")

    apply_seed_and_runtime(args.set_seed, cfg.seed)
    device = get_device(args.device)

    print(f"[Init] pshaplo real tetraploid-potato experiment")
    print(f"[Init] device={device}")
    print(f"[Init] ploidy={args.ploidy}")
    print(f"[Init] regions={regions}")
    print(f"[Init] epochs={cfg.epochs}, ppo_epochs={cfg.ppo.ppo_epochs}")
    print(f"[Init] algo_runs={args.algo_runs}")
    print(f"[Init] node_order_mode={cfg.graph.node_order_mode}")
    print(f"[Init] SWER disabled (real data has no ground-truth haplotypes)")
    if device.type == "cuda":
        print(f"[Init] gpu={torch.cuda.get_device_name(device)}")

    output_root = Path(args.output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_dir).expanduser().resolve()
    print(f"[Init] data_dir={data_root}")

    mec_per_region: list[float] = []
    round_results: list[dict] = []
    for region in regions:
        best_mec, _n_snps = run_region(region, args, cfg, device, data_root=data_root)
        mec_per_region.append(best_mec)
        print(f"[Region done] {region}: best MEC={best_mec:.1f}\n")
        round_results.append({
            "round_name": region,
            "mec_list": [best_mec],
            "swer_list": [],
        })

    mec_mean = float(np.mean(mec_per_region)) if mec_per_region else None
    mec_std = float(np.std(mec_per_region)) if mec_per_region else None

    print("=" * 60)
    print("MEC scores for pshaplo (real tetraploid potato):")
    for region, m in zip(regions, mec_per_region):
        print(f"  {region}: {m:.1f}")
    if mec_mean is not None:
        print(f"Average MEC: {mec_mean:.3f} +/- {mec_std:.3f}")

    results_txt_path = output_root / "soltub20k_real_results.txt"
    save_experiment_results_txt(
        path=results_txt_path,
        experiment_tag="soltub20k_real_tetraploid",
        round_results=round_results,
        overall_mec_mean=mec_mean,
        overall_mec_std=mec_std,
        num_hap=args.ploidy,
    )
    print(f"[Saved] {results_txt_path}")


if __name__ == "__main__":
    main()
