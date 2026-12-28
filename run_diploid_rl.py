"""
Diploid (K=2) haplotype assembly with flat-mode PPO actor-critic + ILS refinement.

This entry point is specifically designed for diploid assembly using the flat
context mode.

Only the parameters the user typically tunes are exposed via CLI; everything
else is sourced from `polyploid_rl/config.py::DEFAULT_CONFIG`.

Usage:
    python run_diploid_rl.py \
        --haplotype-prefix 2_potato30_iter \
        --num-iter 5 \
        --output-dir outputs/diploid \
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
    apply_ablation,
    plot_single_run,
    variant_choices,
    write_mec_curve_csv,
)
from polyploid_rl.config import DEFAULT_CONFIG as POLY_DEFAULT
from polyploid_rl.polyploid_graph_builder import build_polyploid_read_graph
from polyploid_rl.polyploid_ppo import PPOConfig
from polyploid_rl.diploid_trainer import (
    DiploidRLTrainer,
    DiploidTrainConfig,
    make_diploid_instances,
    make_diploid_models,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Diploid (K=2) haplotype assembly with flat-mode PPO + ILS.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--haplotype-prefix", type=str,
                   default="2_potato30_iter",
                   help="Prefix for haplotype directory names (e.g. 2_potato30_iter)")
    p.add_argument("--num-iter", type=int, default=5,
                   help="Number of haplotype files")
    p.add_argument("--algo-runs", type=int, default=5,
                   help="Training runs PER dataset; best (lowest) MEC + its SWER is reported. "
                        "Default: 5 (pass --algo-runs 1 for single-seed ablations)")
    p.add_argument("--set_seed", type=str2bool, nargs="?", const=True, default=None,
                   help="Reproducibility switch. Use `--set_seed` or `--set_seed True` "
                        "to fix the seed (also disables TF32, enables deterministic "
                        "algos). Default OFF: random init + TF32 ON for speed.")
    p.add_argument("--seed", type=int, default=None,
                   help="Random seed. Overrides the config default. "
                        "Only effective when --set_seed is also enabled.")
    p.add_argument("--ablation", type=str, default=None, choices=variant_choices("diploid"),
                   help="Enter ablation mode for a single variant and record/plot the "
                        "MEC-vs-epoch curve. `full` is the no-module-removed reference. "
                        "Omit for a normal (non-ablation) run.")
    p.add_argument("--output-dir", type=str, default="outputs_diploid_rl",
                   help="Output directory for results")
    p.add_argument("--device", type=str, default="cuda:0",
                   help="Device for training (e.g. cuda, cuda:0, cpu)")
    p.add_argument(
        "--data-root", type=str, default=POLY_DEFAULT.data.data_root,
        help="Root directory holding <haplotype_prefix><i>/ dataset dirs",
    )
    p.add_argument("--epochs", type=int, default=None,
                   help="Number of training epochs (default: 600)")
    p.add_argument("--node-order-mode", type=str, default="degree",
                   choices=sorted(NODE_ORDER_MODES),
                   help="Node ordering strategy: hybrid (60%% degree + 40%% random), "
                        "confidence (coverage + degree), "
                        "degree (graph degree), or random. Default: degree")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = copy.deepcopy(POLY_DEFAULT)

    # Apply defaults for parameters not in DEFAULT_CONFIG
    if args.algo_runs is None:
        args.algo_runs = 1 if args.ablation else 5
    if args.set_seed is None:
        args.set_seed = False
    if args.epochs is None:
        args.epochs = 600

    # Allow --seed to override the config default (only matters with --set_seed).
    if args.seed is not None:
        cfg.seed = args.seed

    # Apply node_order_mode from command line to config
    cfg.graph.node_order_mode = args.node_order_mode

    ablation_label = None
    if args.ablation:
        ablation_label = apply_ablation(cfg, args.ablation, "diploid")
        # Disable ILS for all ablation experiments
        cfg.ils.enable_ils = False
        print(f"[Ablation] variant={args.ablation}  ({ablation_label})  rl_algo={cfg.ppo.rl_algo}")

    validate_args({
        "num_hap": 2,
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
    print(f"[Init] Diploid (K=2) flat-mode assembly")
    print(f"[Init] device={device}")
    print(f"[Init] haplotype_prefix={args.haplotype_prefix}")
    print(f"[Init] num_iter={args.num_iter}, algo_runs={args.algo_runs}, epochs={args.epochs}")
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

    evaluator = MECEvaluator(num_hap=2)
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
            num_hap=2,
            min_overlap=cfg.data.min_overlap,
            corr_threshold=cfg.data.corr_threshold,
            min_read_covered_snps=cfg.data.min_read_covered_snps,
        )
        print(
            f"[Graph] {snv_path.stem}: reads={graph.snv_matrix.shape[0]}, "
            f"snps={graph.snv_matrix.shape[1]}, edges={int(graph.adjacency.sum() // 2)}"
        )

        # Graph and GraphInstance (including hand-crafted features) are built
        # once and reused across algo-runs. Each run creates a new model.
        print(f"[Init] Building instances for {snv_path.stem} with node_order_mode={cfg.graph.node_order_mode}")
        instances = make_diploid_instances(
            [(snv_path.stem, str(snv_path), graph)],
            device=device,
            num_hap=2,
        )

        mec_runs: list[float] = []
        swer_runs: list[float] = []
        for r in range(args.algo_runs):
            print(f"\n{'-' * 60}\n  RUN {r + 1}/{args.algo_runs} for {hap_name}\n{'-' * 60}")

            run_out = output_root / hap_name / f"run_{r + 1:02d}"
            actor, critic = make_diploid_models(
                embed_dim=cfg.embed.embed_dim,
                hidden_dim=cfg.embed.hidden_dim,
                n_nodes=graph.snv_matrix.shape[0],
            )
            ppo_cfg = PPOConfig(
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
            train_cfg = DiploidTrainConfig(
                device=str(device),
                num_hap=2,
                epochs=args.epochs,
                node_order_mode=cfg.graph.node_order_mode,
                degree_first_prob=cfg.graph.degree_first_prob,
                local_corr_reward_coef=cfg.reward.local_corr_reward_coef,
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
            )
            trainer = DiploidRLTrainer(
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
                    title=f"{ablation_label} (K=2, seed {cfg.seed})",
                )
                print(f"[Ablation] MEC curve -> {csv_path}")
            mec_r = float(summary["best_mec_mean"])
            swer_r = float(summary.get("best_swer_mean", -1.0))
            mec_runs.append(mec_r)
            swer_runs.append(swer_r)
            print(f"  [Run {r + 1}] MEC={mec_r:.2f} SWER={swer_r:.6f}")

        print(f"MEC scores for Diploid Pshaplo: {mec_runs}")
        print(f"SWER scores for Diploid Pshaplo: {swer_runs}")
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
        num_hap=2,
    )
    print(f"[Save] results saved to {results_txt_path}")


if __name__ == "__main__":
    main()
