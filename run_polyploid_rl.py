"""
Unified haplotype assembly for all ploidy levels (K≥2) with PPO actor-critic + ILS refinement.

This unified entry point handles both diploid (K=2) and polyploid (K≥3) assembly.
All ploidy levels use permutation-equivariant architecture (hap_scorer) by default.

Only the parameters the user typically tunes are exposed via CLI; everything
else is sourced from `polyploid_rl/config.py::DEFAULT_CONFIG`.

Usage:
    # Diploid (K=2)
    python run_polyploid_rl.py \
        --haplotype-prefix 2_potato30_iter \
        --num-hap 2 \
        --output-dir outputs/diploid \
        --device cuda:0

    # Polyploid (K≥3)
    python run_polyploid_rl.py \
        --haplotype-prefix 4_potato10_iter \
        --num-hap 4 \
        --output-dir outputs/tetraploid \
        --device cuda:0
"""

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
    MECEvaluator,
    apply_seed_and_runtime,
    get_device,
    resolve_experiment_groups,
    save_experiment_results_txt,
    select_best_mec_swer_index,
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Unified haplotype assembly for all ploidy levels K≥2 (PPO + ILS).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--haplotype-prefix", type=str,
                   default=POLY_DEFAULT.data.haplotype_prefix,
                   help="Prefix for haplotype directory names "
                        "(e.g. 2_potato30_iter, 3_potato10_iter, 4_potato10_iter)")
    p.add_argument("--num-hap", type=int, default=POLY_DEFAULT.num_hap,
                   help="Ploidy (number of haplotypes, K≥2)")
    p.add_argument("--num-iter", type=int, default=POLY_DEFAULT.data.haplotype_count,
                   help="Number of haplotype files (== num_expt in main_semi.py)")
    p.add_argument("--algo-runs", type=int, default=5,
                   help="Training runs PER dataset; best (lowest) MEC + its SWER is reported. "
                        "Default: 5 for normal runs, 1 for ablation runs")
    p.add_argument("--epochs", type=int, default=POLY_DEFAULT.epochs,
                   help="Number of training epochs")
    p.add_argument("--set_seed", type=str2bool, nargs="?", const=True, default=None,
                   help="Reproducibility switch. Use `--set_seed` or `--set_seed True` "
                        "to fix the seed (also disables TF32, enables deterministic "
                        "algos). Default OFF: random init + TF32 ON for speed.")
    p.add_argument("--seed", type=int, default=None,
                   help="Random seed. Overrides the config default. "
                        "Only effective when --set_seed is also enabled.")
    p.add_argument("--ablation", type=str, default=None, choices=variant_choices("polyploid"),
                   help="Enter ablation mode for a single variant and record/plot the "
                        "MEC-vs-epoch curve. `full` is the no-module-removed reference. "
                        "Omit for a normal (non-ablation) run.")
    p.add_argument("--node-order-mode", type=str, default="degree",
                   choices=sorted(NODE_ORDER_MODES),
                   help="Read access order mode: random, degree, hybrid, confidence. "
                        "Default: degree")
    p.add_argument("--output-dir", type=str, default=POLY_DEFAULT.output_dir,
                   help="Output directory for results")
    p.add_argument("--device", type=str, default=POLY_DEFAULT.device,
                   help="Device for training (e.g. cuda, cuda:0, cpu)")
    p.add_argument(
        "--data-root", type=str, default=POLY_DEFAULT.data.data_root,
        help="Root directory holding <haplotype_prefix><i>/ dataset dirs",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = copy.deepcopy(POLY_DEFAULT)

    # Apply defaults for parameters not in DEFAULT_CONFIG
    if args.algo_runs is None:
        args.algo_runs = 1 if args.ablation else 5
    if args.set_seed is None:
        args.set_seed = False
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1.")
    cfg.epochs = args.epochs

    # Allow --seed to override the config default (only matters with --set_seed).
    if args.seed is not None:
        cfg.seed = args.seed

    # Apply node order mode from command line
    cfg.graph.node_order_mode = args.node_order_mode

    ablation_label = None
    if args.ablation:
        ablation_label = apply_ablation(cfg, args.ablation, "polyploid")
        # Disable ILS for all ablation experiments
        cfg.ils.enable_ils = False
        print(
            f"[Ablation] variant={args.ablation}  ({ablation_label})  "
            f"rl_algo={cfg.ppo.rl_algo}  ILS=OFF  "
            f"K>10 likelihood rule="
            f"{'OFF (reward coefficients kept literal)' if args.ablation in REWARD_ABLATIONS else 'ON'}"
        )
        if args.ablation == "equivariant_mode_k2" and int(args.num_hap) != 2:
            raise ValueError(
                "--ablation equivariant_mode_k2 is the K=2 arm of the diploid decoder "
                f"comparison and must be run with --num-hap 2 (got {args.num_hap})."
            )

    validate_args({
        "num_hap": args.num_hap,
        "haplotype_count": args.num_iter,
        "critic_huber_beta": cfg.ppo.critic_huber_beta,
        "degree_first_prob": cfg.graph.degree_first_prob,
        "node_order_mode": cfg.graph.node_order_mode,
        "valid_node_order_modes": NODE_ORDER_MODES,
    })
    if args.algo_runs < 1:
        raise ValueError("--algo-runs must be >= 1.")

    apply_seed_and_runtime(args.set_seed, cfg.seed)

    device = get_device(args.device)
    print(f"[Init] device={device}")
    print(f"[Init] num_hap={args.num_hap}")
    print(f"[Init] haplotype_prefix={args.haplotype_prefix}")
    print(f"[Init] num_iter={args.num_iter}, algo_runs={args.algo_runs}, epochs={cfg.epochs}")
    print(f"[Init] ppo_epochs={cfg.ppo.ppo_epochs}")
    print(f"[Init] node_order_mode={cfg.graph.node_order_mode}")
    print("[Init] SWER policy: exact, computed once on the best-MEC result")
    if device.type == "cuda":
        print(f"[Init] gpu={torch.cuda.get_device_name(device)}")

    groups = resolve_experiment_groups(
        data_root=Path(args.data_root).expanduser().resolve(),
        haplotype_prefix=args.haplotype_prefix,
        haplotype_count=args.num_iter,
    )

    evaluator = MECEvaluator(num_hap=args.num_hap)
    output_root = Path(args.output_dir).expanduser().resolve()

    mec_expt: list[float] = []
    swer_expt: list[float] = []
    round_results: list[dict] = []

    for file_idx, (hap_name, snv_path) in enumerate(groups, start=1):
        print(f"\n{'=' * 60}")
        print(f"[File {file_idx}/{len(groups)}] {hap_name}  ({args.algo_runs} runs on one dataset)")
        print(f"{'=' * 60}")

        graph = build_polyploid_read_graph(
            snv_path,
            num_hap=args.num_hap,
            min_overlap=cfg.data.min_overlap,
            corr_threshold=cfg.data.corr_threshold,
            min_read_covered_snps=cfg.data.min_read_covered_snps,
            estimated_error_min=cfg.reward.estimated_error_min,
            estimated_error_max=cfg.reward.estimated_error_max,
            estimated_error_default=cfg.reward.estimated_error_default,
        )
        print(
            f"[Graph] {snv_path.stem}: reads={graph.snv_matrix.shape[0]}, "
            f"snps={graph.snv_matrix.shape[1]}, edges={int(graph.adjacency.sum() // 2)}"
        )

        # Graph and GraphInstance (including hand-crafted features) are built
        # once and reused across algo-runs. Each run creates a new model.
        print(f"[Init] Building instances for {snv_path.stem} with node_order_mode={cfg.graph.node_order_mode}")
        instances = make_instances(
            [(snv_path.stem, str(snv_path), graph)],
            device=device,
            num_hap=args.num_hap,
        )

        mec_runs: list[float] = []
        swer_runs: list[float] = []
        for r in range(args.algo_runs):
            print(f"\n{'-' * 60}\n  RUN {r + 1}/{args.algo_runs} for {hap_name}\n{'-' * 60}")

            run_out = output_root / hap_name / f"run_{r + 1:02d}"
            actor, critic = make_models(
                num_hap=args.num_hap,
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
            train_cfg = PolyTrainerConfig(
                device=str(device),
                num_hap=args.num_hap,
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
                record_mec_curve=bool(args.ablation),
                # Reward-ablation variants keep the literal coefficients even
                # when K>10; every other run keeps the main-model K>10 policy.
                auto_zero_likelihood_above_k=args.ablation not in REWARD_ABLATIONS,
            )
            trainer = PolyploidRLTrainer(
                instances=instances,
                actor=actor,
                critic=critic,
                ppo_cfg=ppo_cfg,
                train_cfg=train_cfg,
                evaluator=evaluator,
            )
            summary = trainer.train()
            if args.ablation:
                abl_dir = output_root / "ablation" / args.ablation / f"seed{cfg.seed}" / f"{hap_name}_run{r + 1:02d}"
                csv_path = abl_dir / "mec_curve.csv"
                write_mec_curve_csv(
                    str(csv_path), trainer.mec_curve_rows,
                    variant=args.ablation, label=ablation_label, seed=cfg.seed,
                )
                plot_single_run(
                    str(csv_path), str(abl_dir / "mec_curve.png"),
                    title=f"{ablation_label} (K={args.num_hap}, seed {cfg.seed})",
                )
                print(f"[Ablation] MEC curve -> {csv_path}")
            mec_r = float(summary["best_mec_mean"])
            swer_r = float(summary.get("best_swer_mean", -1.0))
            mec_runs.append(mec_r)
            swer_runs.append(swer_r)
            print(f"  [Run {r + 1}] MEC={mec_r:.2f} SWER={swer_r:.6f}")

        print(f"MEC scores for PshaploPolyploid: {mec_runs}")
        print(f"SWER scores for PshaploPolyploid: {swer_runs}")
        r_best = select_best_mec_swer_index(mec_runs, swer_runs)
        print("Best MEC: %.3f, Corresponding SWER: %.3f" % (mec_runs[r_best], swer_runs[r_best]))
        mec_expt.append(mec_runs[r_best])
        swer_expt.append(swer_runs[r_best])
        round_results.append({
            "round_name": hap_name,
            "mec_list": mec_runs,
            "swer_list": swer_runs,
        })

    mec_mean = float(np.mean(mec_expt)) if mec_expt else None
    mec_std = float(np.std(mec_expt)) if mec_expt else None
    swer_mean = float(np.mean(swer_expt)) if swer_expt else None
    swer_std = float(np.std(swer_expt)) if swer_expt else None

    print(f"\n{'=' * 60}")
    if mec_mean is not None:
        print("Average MEC: %.3f +/- %.3f" % (mec_mean, mec_std))
    if swer_mean is not None:
        print("Average SWER: %.3f +/- %.3f" % (swer_mean, swer_std))

    results_txt_path = output_root / f"{args.haplotype_prefix}_results.txt"
    save_experiment_results_txt(
        path=results_txt_path,
        experiment_tag=args.haplotype_prefix,
        round_results=round_results,
        overall_mec_mean=mec_mean,
        overall_mec_std=mec_std,
        overall_swer_mean=swer_mean,
        overall_swer_std=swer_std,
        num_hap=args.num_hap,
    )
    print(f"[Save] results saved to {results_txt_path}")


if __name__ == "__main__":
    main()
