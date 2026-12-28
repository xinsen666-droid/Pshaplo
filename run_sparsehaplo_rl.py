"""
Sparse-real-data haplotype assembly with read-overlap graph + PPO actor-critic.

Supports all ploidy levels K≥2. Chunking strategy mirrors DeepHapNet:
  - chunk_size=100 SNPs, overlap_frac=0.1 (constants, edit below to change)
  - best_match Hamming alignment on overlap region
  - MEC / SWER computed identically to DeepHapNet for public comparison
  - Multi-GPU parallel via multiprocessing.Pool

Usage:
    python run_sparsehaplo_rl.py \
        --snv-matrix /path/to/SNV_matrix.txt \
        --gt-file /path/to/true_haplotypes.txt \
        --num-hap 2 \
        --epochs 600 \
        --output-dir test_output \
        --num-gpus 3 \
        --min-read-covered-snps 1 \
        --min-overlap 1
"""

from __future__ import annotations

# Ensure the repository root is on sys.path regardless of the working directory
# (must execute before local package imports and before multiprocessing.spawn
# workers re-import this module).
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
import json
import multiprocessing as mp
import os
import resource
import subprocess
import threading
import time
from datetime import datetime
from typing import Tuple

import numpy as np
import torch

from common import (
    MEC,
    MECEvaluator,
    NODE_ORDER_MODES,
    SWER,
    apply_seed_and_runtime,
    best_match,
    chunk_data,
    load_snv_matrix,
    read_hap,
    str2bool,
    validate_args,
)
from polyploid_rl.config import DEFAULT_CONFIG
from polyploid_rl.polyploid_graph_builder import build_polyploid_read_graph
from polyploid_rl.polyploid_ppo import PPOConfig
from polyploid_rl.polyploid_trainer import (
    PolyploidRLTrainer,
    TrainConfig as TrainerConfig,
    make_instances,
    make_models,
)
from polyploid_rl.diploid_trainer import (
    DiploidRLTrainer,
    DiploidTrainConfig,
    make_diploid_models,
)

# Chunking constants.
CHUNK_SIZE: int = 100
OVERLAP_FRAC: float = 0.1

# Nucleotide -> int encoding (A/C/G/T -> 1/2/3/4).
_BASE_TO_INT: dict[str, int] = {
    "A": 1, "C": 2, "G": 3, "T": 4, "-": 0, "N": -1,
    "a": 1, "c": 2, "g": 3, "t": 4, "n": -1,
}


class ResourceMonitor:
    """Zero-dependency process-tree Host RAM (RSS/PSS), GPU VRAM, and wall-clock monitor."""

    def __init__(self, track_gpu: bool = True, cpu_interval: float = 0.25, gpu_interval: float = 0.5):
        self.track_gpu = bool(track_gpu)
        self.cpu_interval = float(cpu_interval)
        self.gpu_interval = float(gpu_interval)
        self._root_pid = os.getpid()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._start_ts = 0.0
        self._last_gpu_ts = -1e18
        self._peak_host_rss_kb = 0.0
        self._peak_host_pss_kb = 0.0
        self._peak_gpu_per_gpu_mb = 0.0
        self._peak_gpu_total_mb = 0.0
        self._max_active_gpus = 0
        self._max_tree_procs = 1
        self._cpu_samples = 0
        self._gpu_samples = 0

    @staticmethod
    def _collect_tree_pids(root_pid: int) -> set[int]:
        if not os.path.isdir("/proc"):
            return {root_pid}
        children: dict[int, list[int]] = {}
        try:
            entries = os.listdir("/proc")
        except OSError:
            return {root_pid}
        for name in entries:
            if not name.isdigit():
                continue
            pid = int(name)
            try:
                with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as f:
                    stat_str = f.read()
                rparen = stat_str.rindex(")")
                ppid = int(stat_str[rparen + 2 :].split()[1])
                children.setdefault(ppid, []).append(pid)
            except (OSError, ValueError, IndexError):
                continue
        tree: set[int] = set()
        queue = [root_pid]
        while queue:
            cur = queue.pop()
            if cur in tree:
                continue
            tree.add(cur)
            queue.extend(children.get(cur, ()))
        return tree or {root_pid}

    @staticmethod
    def _sample_host_ram_kb(tree_pids: set[int]) -> tuple[float, float]:
        if not os.path.isdir("/proc"):
            ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            rss_kb = ru_max / 1024.0 if sys.platform == "darwin" else ru_max
            return rss_kb, rss_kb
        total_rss_kb = 0.0
        total_pss_kb = 0.0
        for pid in tree_pids:
            pid_rss_kb = 0.0
            try:
                with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            parts = line.split()
                            if len(parts) >= 2:
                                pid_rss_kb = float(parts[1])
                            break
            except (OSError, ValueError):
                continue
            total_rss_kb += pid_rss_kb
            pid_pss_kb = None
            try:
                with open(f"/proc/{pid}/smaps_rollup", "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if line.startswith("Pss:"):
                            parts = line.split()
                            if len(parts) >= 2:
                                pid_pss_kb = float(parts[1])
                            break
            except (OSError, ValueError):
                pid_pss_kb = None
            total_pss_kb += pid_pss_kb if pid_pss_kb is not None else pid_rss_kb
        return total_rss_kb, total_pss_kb

    @staticmethod
    def _sample_gpu_vram_mb(tree_pids: set[int]) -> tuple[float, float, int]:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode != 0:
                return 0.0, 0.0, 0
        except (FileNotFoundError, subprocess.SubprocessError, OSError):
            return 0.0, 0.0, 0

        per_gpu: dict[str, float] = {}
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                pid = int(parts[0])
                gpu_uuid = parts[1]
                mem_mb = float(parts[2])
            except ValueError:
                continue
            if pid in tree_pids:
                per_gpu[gpu_uuid] = per_gpu.get(gpu_uuid, 0.0) + mem_mb
        if not per_gpu:
            return 0.0, 0.0, 0
        return max(per_gpu.values()), sum(per_gpu.values()), len(per_gpu)

    def _sample_once(self, force_gpu: bool = False) -> None:
        pids = self._collect_tree_pids(self._root_pid)
        rss_kb, pss_kb = self._sample_host_ram_kb(pids)
        now = time.perf_counter()
        do_gpu = self.track_gpu and (force_gpu or (now - self._last_gpu_ts >= self.gpu_interval))
        gpu_per = gpu_tot = 0.0
        n_gpus = 0
        if do_gpu:
            gpu_per, gpu_tot, n_gpus = self._sample_gpu_vram_mb(pids)
        with self._lock:
            self._max_tree_procs = max(self._max_tree_procs, len(pids))
            self._cpu_samples += 1
            self._peak_host_rss_kb = max(self._peak_host_rss_kb, rss_kb)
            self._peak_host_pss_kb = max(self._peak_host_pss_kb, pss_kb)
            if do_gpu:
                self._last_gpu_ts = now
                self._gpu_samples += 1
                self._peak_gpu_per_gpu_mb = max(self._peak_gpu_per_gpu_mb, gpu_per)
                self._peak_gpu_total_mb = max(self._peak_gpu_total_mb, gpu_tot)
                self._max_active_gpus = max(self._max_active_gpus, n_gpus)

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.cpu_interval):
            try:
                self._sample_once(force_gpu=False)
            except Exception:
                pass

    def start(self) -> "ResourceMonitor":
        self._stop_event.clear()
        self._start_ts = time.perf_counter()
        self._last_gpu_ts = -1e18
        self._sample_once(force_gpu=self.track_gpu)
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        if self._start_ts <= 0.0:
            return {}
        end_ts = time.perf_counter()
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            self._sample_once(force_gpu=False)
        except Exception:
            pass
        with self._lock:
            stats = {
                "wall_time_sec": round(end_ts - self._start_ts, 3),
                "peak_host_ram_rss_mb": round(self._peak_host_rss_kb / 1024.0, 2),
                "peak_host_ram_pss_mb": round(self._peak_host_pss_kb / 1024.0, 2),
                "peak_gpu_vram_per_gpu_mb": round(self._peak_gpu_per_gpu_mb, 2) if self.track_gpu else None,
                "peak_gpu_vram_total_mb": round(self._peak_gpu_total_mb, 2) if self.track_gpu else None,
                "max_active_gpus": self._max_active_gpus if self.track_gpu else 0,
                "max_tree_processes": self._max_tree_procs,
                "cpu_samples": self._cpu_samples,
                "gpu_samples": self._gpu_samples,
            }
        self._start_ts = 0.0
        return stats

    @staticmethod
    def print_summary(stats: dict, label: str = "Run") -> None:
        if not stats:
            return
        print(f"\n================ Resource Summary ({label}) ================")
        print(f"Assembly Wall-Clock Time      : {stats['wall_time_sec']:.3f} s")
        print(f"Peak Host RAM (Tree RSS)      : {stats['peak_host_ram_rss_mb']:.2f} MB")
        print(f"Peak Host RAM (Tree PSS)      : {stats['peak_host_ram_pss_mb']:.2f} MB")
        if stats.get("peak_gpu_vram_per_gpu_mb") is not None:
            print(f"Peak GPU VRAM (Per-GPU Max)   : {stats['peak_gpu_vram_per_gpu_mb']:.2f} MB")
            print(f"Peak GPU VRAM (All-GPU Total) : {stats['peak_gpu_vram_total_mb']:.2f} MB")
            print(f"Max Active GPUs               : {stats['max_active_gpus']}")
        else:
            print("Peak GPU VRAM                 : N/A (CPU only)")
        print(
            f"Max Tree Processes / Samples  : {stats['max_tree_processes']} "
            f"(cpu={stats['cpu_samples']}, gpu={stats['gpu_samples']})"
        )
        print("================================================================")

    @staticmethod
    def save_json(stats: dict, out_path: str | os.PathLike) -> None:
        if not stats:
            return
        path_str = os.fspath(out_path)
        parent = os.path.dirname(path_str)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path_str, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
            f.write("\n")


def _infer_snv_pos_path(snv_matrix_path: str | Path) -> Path:
    """Best-effort location of the SNP position file next to the SNV matrix."""
    p = Path(snv_matrix_path)
    name = p.name
    if name.endswith("_SNV_matrix.txt"):
        prefix = name[: -len("_SNV_matrix.txt")]
    else:
        prefix = p.stem
    return p.parent / f"{prefix}_SNV_pos.txt"


def _load_ground_truth_haplotypes(
    gt_path: str | Path,
    n_snps: int,
    snv_matrix_path: str | Path,
) -> np.ndarray:
    """Load ground-truth haplotypes for SWER, auto-detecting the file format.

    Supported formats:
      * FASTA (a line starting with '>'): nucleotide letters are mapped via
        ``_BASE_TO_INT``. If each sequence already has exactly ``n_snps`` columns
        it is used directly (SNP-restricted truth, the usual DeepHapNet layout);
        otherwise it is treated as a full-length reference and the SNP columns
        are extracted using ``<prefix>_SNV_pos.txt`` next to the SNV matrix
        (1-indexed positions, matching ``common.swer.read_true_hap``).
      * Plain whitespace-separated integer matrix: delegated to ``read_hap``.

    SWER (vector/switch error) is invariant to a consistent global allele
    relabeling, so mapping ACGT->1234 stays comparable to a 1/2-encoded SNV
    matrix exactly as in DeepHapNet/XHap.
    """
    gt_path = Path(gt_path)
    lines = gt_path.read_text(encoding="utf-8").splitlines()
    has_header = any(ln.lstrip().startswith(">") for ln in lines if ln.strip())
    if not has_header:
        return read_hap(str(gt_path))  # plain numeric matrix

    seqs: list[str] = []
    cur: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            if cur:
                seqs.append("".join(cur))
                cur = []
        else:
            cur.append(s)
    if cur:
        seqs.append("".join(cur))
    if not seqs:
        raise ValueError(f"No sequences parsed from FASTA gt-file: {gt_path}")
    seq_len = len(seqs[0])
    if any(len(s) != seq_len for s in seqs):
        raise ValueError(f"FASTA gt-file has inconsistent sequence lengths: {gt_path}")

    if seq_len == n_snps:
        # Already restricted to SNP positions.
        return np.array(
            [[_BASE_TO_INT.get(ch, -1) for ch in s] for s in seqs], dtype=np.int16
        )

    # Full-length reference -> extract SNP columns via the position file.
    pos_path = _infer_snv_pos_path(snv_matrix_path)
    if not pos_path.is_file():
        raise ValueError(
            f"gt-file is full-length (len={seq_len} != n_snps={n_snps}) but no SNP "
            f"position file was found at {pos_path}; cannot extract SNP columns."
        )
    pos = np.array(
        [int(x) - 1 for x in pos_path.read_text(encoding="utf-8").split()],
        dtype=np.int64,
    )  # 1-indexed -> 0-indexed, matching read_true_hap
    if pos.size != n_snps:
        raise ValueError(
            f"SNP position count ({pos.size}) != n_snps ({n_snps}) for {pos_path}."
        )
    if int(pos.max(initial=-1)) >= seq_len:
        raise ValueError(
            f"SNP positions exceed gt sequence length ({int(pos.max())} >= {seq_len})."
        )
    return np.array(
        [[_BASE_TO_INT.get(s[p], -1) for p in pos] for s in seqs], dtype=np.int16
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sparse haplotype assembly with PPO, chunked + multi-GPU.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--snv-matrix", type=str, required=True,
                   help="Path to *_SNV_matrix.txt (sparse format)")
    p.add_argument("--gt-file", type=str, default=None,
                   help="Ground truth haplotypes (e.g. *_true_haplotypes.txt). "
                        "If provided, SWER is computed.")
    p.add_argument("--num-hap", type=int, default=DEFAULT_CONFIG.num_hap,
                   help="Ploidy")
    p.add_argument("--epochs", type=int, default=DEFAULT_CONFIG.epochs,
                   help="Training epochs per chunk")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Output directory. Default: outputs_sparse_haplo_rl")
    p.add_argument("--num-gpus", type=int, default=None,
                   help="Number of GPUs to use in parallel (default: all available)")
    p.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed,
                   help="Random seed used only when --set_seed is on")
    p.add_argument("--set_seed", type=str2bool, nargs="?", const=True, default=None,
                   help="Reproducibility switch. Use `--set_seed` or `--set_seed True` to "
                        "fix the seed (also disables TF32, enables deterministic algos). "
                        "Default OFF: random init + TF32 ON for speed (NOT reproducible).")
    p.add_argument("--min-read-covered-snps", type=int,
                   default=1,
                   help="Minimum SNPs a read must cover")
    p.add_argument("--min-overlap", type=int,
                   default=1,
                   help="Minimum overlapping SNPs for an edge")
    p.add_argument("--res-file", type=str, default=None,
                   help="If set, APPEND this run's final whole-chromosome MEC/SWER "
                        "to this shared file (one line per run). Lets multiple runs "
                        "(e.g. multi-run shell scripts) collect all results in one place.")
    p.add_argument("--use-flat-mode", type=str2bool, nargs="?", const=True, default=False,
                   help="Use flat-mode architecture (1-dim context, ctx_proj + decoder) "
                        "instead of equivariant mode (K-dim context, hap_scorer). "
                        "Only valid for K=2. Default: False (equivariant mode).")
    p.add_argument("--node-order-mode", type=str, default="degree",
                   choices=sorted(NODE_ORDER_MODES),
                   help="Node ordering strategy: hybrid (60%% degree + 40%% random), "
                        "confidence (coverage + degree), "
                        "degree (graph degree), or random. Default: degree")
    return p.parse_args()


def _build_worker_dict(args: argparse.Namespace) -> dict:
    """
    Pickle-friendly dict snapshot of (CLI args + config defaults) for child workers.
    Workers cannot access argparse.Namespace cleanly across processes, so we flatten
    everything they need into a plain dict here.
    """
    cfg = DEFAULT_CONFIG
    return {
        # CLI-controlled
        "num_hap": args.num_hap,
        "epochs": args.epochs,
        "seed": args.seed,
        "set_seed": args.set_seed,
        "min_overlap": args.min_overlap,
        "min_read_covered_snps": args.min_read_covered_snps,
        "use_flat_mode": args.use_flat_mode,
        # Graph / config defaults
        "corr_threshold": cfg.data.corr_threshold,
        "node_order_mode": args.node_order_mode,
        "degree_first_prob": cfg.graph.degree_first_prob,
        # Reward (polyploid-specific)
        "local_corr_reward_coef": cfg.reward.local_corr_reward_coef,
        "consensus_delta_reward_coef": cfg.reward.consensus_delta_reward_coef,
        "likelihood_reward_coef": cfg.reward.likelihood_reward_coef,
        # Model architecture
        "embed_dim": cfg.embed.embed_dim,
        "hidden_dim": cfg.embed.hidden_dim,
        # Temperature
        "enable_temperature": cfg.temperature.enable_temperature,
        "temperature_start": cfg.temperature.temperature_start,
        "temperature_end": cfg.temperature.temperature_end,
        # PPO
        "ppo_epochs": cfg.ppo.ppo_epochs,
        "gamma": cfg.ppo.gamma,
        "gae_lambda": cfg.ppo.gae_lambda,
        "clip_ratio": cfg.ppo.clip_ratio,
        "entropy_coef": cfg.ppo.entropy_coef,
        "entropy_coef_end": cfg.ppo.entropy_coef_end,
        "value_coef": cfg.ppo.value_coef,
        "actor_lr": cfg.ppo.actor_lr,
        "critic_lr": cfg.ppo.critic_lr,
        "critic_huber_beta": cfg.ppo.critic_huber_beta,
        "max_grad_norm": cfg.ppo.max_grad_norm,
        # ILS (default ON)
        "ils_local_passes": cfg.ils.local_passes,
        "ils_tabu_epochs": cfg.ils.local_tabu_epochs,
        "ils_kick_ratio": cfg.ils.kick_ratio,
        "ils_max_iters": cfg.ils.ils_max_iters,
        "use_torch_compile": cfg.use_torch_compile,
    }


_WORKER_GPU_ID: int | None = None


def _init_worker(gpu_queue) -> None:
    """Pin each spawned worker permanently to one GPU to avoid cross-GPU context leaks."""
    global _WORKER_GPU_ID
    _WORKER_GPU_ID = int(gpu_queue.get())
    if _WORKER_GPU_ID >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(_WORKER_GPU_ID)


def _train_chunk_worker(
    start_pos: int,
    chunk_mat: np.ndarray,
    args_dict: dict,
    output_root_str: str,
) -> Tuple[int, np.ndarray, float]:
    """One process trains one chunk on one pinned GPU."""
    gpu_id = int(_WORKER_GPU_ID) if _WORKER_GPU_ID is not None else -1
    if gpu_id >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")

    # Spawned worker: apply the same seed/TF32 policy as the main process.
    # When set_seed is on, derive a per-chunk seed (seed + start_pos) so chunks
    # differ but the whole run stays reproducible. verbose=False to avoid
    # one [Init] line per chunk.
    apply_seed_and_runtime(
        args_dict["set_seed"], int(args_dict["seed"]) + int(start_pos), verbose=False
    )

    chunk_name = f"chunk_{start_pos:05d}"
    print(f"\n[Chunk {chunk_name}][GPU {gpu_id}] "
          f"reads={chunk_mat.shape[0]} snps={chunk_mat.shape[1]}")

    graph = build_polyploid_read_graph(
        chunk_mat,
        num_hap=args_dict["num_hap"],
        min_overlap=args_dict["min_overlap"],
        corr_threshold=args_dict["corr_threshold"],
        min_read_covered_snps=args_dict["min_read_covered_snps"],
    )

    instances = make_instances(
        [(chunk_name, "", graph)],
        device=device,
        num_hap=args_dict["num_hap"],
    )

    # Create models based on mode
    use_flat_mode = args_dict.get("use_flat_mode", False)
    if use_flat_mode:
        if args_dict["num_hap"] != 2:
            raise ValueError("--use-flat-mode is only valid for K=2 (diploid).")
        actor, critic = make_diploid_models(
            embed_dim=args_dict.get("embed_dim", 32),
            hidden_dim=args_dict.get("hidden_dim", 256),
            n_nodes=instances[0].read_count,
        )
    else:
        actor, critic = make_models(
            num_hap=args_dict["num_hap"],
            embed_dim=args_dict.get("embed_dim", 32),
            hidden_dim=args_dict.get("hidden_dim", 256),
            n_nodes=instances[0].read_count,
        )

    ppo_cfg = PPOConfig(
        gamma=args_dict["gamma"],
        gae_lambda=args_dict["gae_lambda"],
        clip_ratio=args_dict["clip_ratio"],
        entropy_coef=args_dict["entropy_coef"],
        entropy_coef_end=args_dict["entropy_coef_end"],
        value_coef=args_dict["value_coef"],
        actor_lr=args_dict["actor_lr"],
        critic_lr=args_dict["critic_lr"],
        critic_huber_beta=args_dict["critic_huber_beta"],
        max_grad_norm=args_dict["max_grad_norm"],
        ppo_epochs=args_dict["ppo_epochs"],
    )

    evaluator = MECEvaluator(num_hap=args_dict["num_hap"])

    # Create trainer based on mode
    if use_flat_mode:
        train_cfg = DiploidTrainConfig(
            device=str(device),
            epochs=args_dict["epochs"],
            node_order_mode=args_dict["node_order_mode"],
            degree_first_prob=args_dict.get("degree_first_prob", 0.6),
            local_corr_reward_coef=args_dict.get("local_corr_reward_coef", 0.1),
            enable_temperature=args_dict["enable_temperature"],
            temperature_start=args_dict["temperature_start"],
            temperature_end=args_dict["temperature_end"],
            use_torch_compile=args_dict.get("use_torch_compile", True),
            ils_local_passes=args_dict["ils_local_passes"],
            ils_tabu_epochs=args_dict["ils_tabu_epochs"],
            ils_kick_ratio=args_dict["ils_kick_ratio"],
            ils_max_iters=args_dict["ils_max_iters"],
            enable_ils=True,
            output_dir=str(Path(output_root_str) / chunk_name),
        )
        trainer = DiploidRLTrainer(
            instances=instances,
            actor=actor,
            critic=critic,
            ppo_cfg=ppo_cfg,
            train_cfg=train_cfg,
            evaluator=evaluator,
        )
    else:
        train_cfg = TrainerConfig(
            device=str(device),
            num_hap=args_dict["num_hap"],
            epochs=args_dict["epochs"],
            node_order_mode=args_dict["node_order_mode"],
            degree_first_prob=args_dict.get("degree_first_prob", 0.6),
            local_corr_reward_coef=args_dict.get("local_corr_reward_coef", 0.1),
            consensus_delta_reward_coef=args_dict.get("consensus_delta_reward_coef", 1.0),
            likelihood_reward_coef=args_dict.get("likelihood_reward_coef", 0.5),
            enable_temperature=args_dict["enable_temperature"],
            temperature_start=args_dict["temperature_start"],
            temperature_end=args_dict["temperature_end"],
            use_torch_compile=args_dict.get("use_torch_compile", True),
            ils_local_passes=args_dict["ils_local_passes"],
            ils_tabu_epochs=args_dict["ils_tabu_epochs"],
            ils_kick_ratio=args_dict["ils_kick_ratio"],
            ils_max_iters=args_dict["ils_max_iters"],
            enable_ils=True,
            output_dir=str(Path(output_root_str) / chunk_name),
        )
        trainer = PolyploidRLTrainer(
            instances=instances,
            actor=actor,
            critic=critic,
            ppo_cfg=ppo_cfg,
            train_cfg=train_cfg,
            evaluator=evaluator,
        )
    trainer.train()

    instance = instances[0]
    if instance.best_result is None:
        raise RuntimeError(f"Chunk {chunk_name} produced no result.")

    hap_chunk = instance.best_result.haplotypes.astype(int)
    mec = float(instance.best_mec)
    print(f"[Chunk {chunk_name}][GPU {gpu_id}] best MEC={mec:.2f} "
          f"hap_shape={hap_chunk.shape}")
    return start_pos, hap_chunk, mec


def main() -> None:
    args = parse_args()

    # Apply defaults for parameters not in DEFAULT_CONFIG
    if args.set_seed is None:
        args.set_seed = False
    if args.output_dir is None:
        args.output_dir = "outputs_sparse_haplo_rl"

    validate_args({
        "num_hap": args.num_hap,
        "haplotype_count": 1,
        "critic_huber_beta": DEFAULT_CONFIG.ppo.critic_huber_beta,
        "degree_first_prob": DEFAULT_CONFIG.graph.degree_first_prob,
        "node_order_mode": args.node_order_mode,
        "valid_node_order_modes": NODE_ORDER_MODES,
    })
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1.")
    if args.min_read_covered_snps < 1:
        raise ValueError("--min-read-covered-snps must be >= 1.")
    if args.min_overlap < 1:
        raise ValueError("--min-overlap must be >= 1.")

    apply_seed_and_runtime(args.set_seed, args.seed)

    # Determine GPU list (DeepHapNet-style: default = all visible GPUs).
    # GPU ids are assigned in ascending order, so --num-gpus N maps to
    # cuda:0 .. cuda:(N-1):  1 -> cuda:0,  3 -> cuda:0, cuda:1, cuda:2.
    # To pin the run to specific physical devices, set CUDA_VISIBLE_DEVICES
    # (e.g. CUDA_VISIBLE_DEVICES=3,1,5) instead of editing this list.
    ngpu_avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if args.num_gpus is not None and int(args.num_gpus) > 0 and ngpu_avail == 0:
        raise ValueError(
            f"--num-gpus={args.num_gpus} was requested but no CUDA device is visible."
        )
    num_gpus = args.num_gpus if args.num_gpus is not None else ngpu_avail
    use_cuda = int(num_gpus) > 0 and ngpu_avail > 0
    if use_cuda:
        if int(num_gpus) > int(ngpu_avail):
            raise ValueError(
                f"--num-gpus={num_gpus} exceeds the {ngpu_avail} visible CUDA device(s)."
            )
        num_gpus = int(num_gpus)
        gpu_list = list(range(num_gpus))
    else:
        num_gpus = 1
        gpu_list = [-1]
    print(f"[Init] num_gpus={num_gpus}  gpu_list={gpu_list}")
    print(f"[Init] num_hap={args.num_hap}, epochs={args.epochs}")
    print(f"[Init] chunk_size={CHUNK_SIZE}, overlap_frac={OVERLAP_FRAC}")
    if use_cuda:
        for gid in gpu_list:
            print(f"[Init] GPU {gid}: {torch.cuda.get_device_name(gid)}")

    datapath = Path(args.snv_matrix).expanduser().resolve()
    output_root = Path(args.output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    savepath = output_root / (datapath.stem + "_haplo_rl_hap_matrix.npz")
    savepath.parent.mkdir(parents=True, exist_ok=True)

    monitor = ResourceMonitor(track_gpu=use_cuda).start()
    pool = None
    resource_stats: dict = {}
    try:
        print(f"[Load] reading {datapath}")
        snv_full = load_snv_matrix(datapath)
        print(f"[Load] full matrix shape: {snv_full.shape}")

        print(f"[Chunk] size={CHUNK_SIZE} overlap={OVERLAP_FRAC}")
        chunks = chunk_data(snv_full, chunk_size=CHUNK_SIZE, overlap_frac=OVERLAP_FRAC)
        print(f"[Chunk] total chunks: {len(chunks)}")
        if len(chunks) == 0:
            raise ValueError("No valid chunks produced from SNV matrix.")

        hap_full = np.zeros((args.num_hap, snv_full.shape[1]), dtype=int)
        recon_end = 0

        args_dict = _build_worker_dict(args)

        start_time = time.time()
        chunk_mecs: list[float] = []

        ctx = mp.get_context("spawn")
        gpu_queue = ctx.Queue()
        for gid in gpu_list:
            gpu_queue.put(int(gid))
        pool = ctx.Pool(processes=num_gpus, initializer=_init_worker, initargs=(gpu_queue,))
        print(f"[Pool] created process pool with {num_gpus} workers pinned to GPUs {gpu_list}")

        for d in range(0, len(chunks), num_gpus):
            batch = chunks[d:d + num_gpus]
            print(f"\n[Pool] launching chunks {[s for s, _ in batch]} on GPU pool {gpu_list}")

            results = pool.starmap(
                _train_chunk_worker,
                [(start, mat, args_dict, str(output_root)) for start, mat in batch],
            )

            for pos, hap_chunk, mec in results:
                print(f"[Stitch] chunk pos={pos} MEC={mec:.2f}")
                chunk_mecs.append(mec)
                if pos == 0:
                    hap_full[:, :hap_chunk.shape[1]] = hap_chunk
                    recon_end = hap_chunk.shape[1]
                else:
                    overlap_len = recon_end - pos
                    rec_hap = hap_full[:, pos:recon_end]
                    match = best_match(rec_hap, hap_chunk[:, :overlap_len])
                    hap_full[:, pos:pos + hap_chunk.shape[1]] = hap_chunk[match, :]
                    recon_end = pos + hap_chunk.shape[1]

            slice_end = min(recon_end, snv_full.shape[1])
            mec_so_far = MEC(snv_full[:, :slice_end], hap_full[:, :slice_end])
            print(f"[Status] recon_end={recon_end}  MEC(so_far)={mec_so_far}")

        pool.close()
        pool.join()
        pool = None

        elapsed = time.time() - start_time
        print(f"\n[Done] all chunks trained in {elapsed:.1f}s")

        # Persist the reconstructed haplotype BEFORE stopping the monitor and
        # BEFORE ground-truth SWER/final evaluation so assembly runtime & peak
        # memory stop strictly at output persistence.
        np.savez(savepath, hap=hap_full)
        print(f"[Save] result saved to {savepath}")
        resource_stats = monitor.stop()
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        if not resource_stats:
            monitor.stop()

    ResourceMonitor.print_summary(resource_stats, "Pshaplo")
    resource_json_path = output_root / f"{datapath.stem}_resource_usage.json"
    ResourceMonitor.save_json(resource_stats, resource_json_path)
    print(f"[Save] resource usage saved to {resource_json_path}")

    # Final evaluation (DeepHapNet-compatible)
    mec_full = int(MEC(snv_full, hap_full))
    nblocks = int(np.sum(np.sum(hap_full != 0, axis=0) == 0) + 1)
    print(f"[Final] MEC = {mec_full}")
    print(f"[Final] nblocks = {nblocks}")

    swer_full: float | None = None
    if args.gt_file:
        gt_path = Path(args.gt_file).expanduser().resolve()
        if not gt_path.exists():
            print(f"[Warn] gt-file not found: {gt_path}")
        else:
            try:
                true_hap = _load_ground_truth_haplotypes(
                    gt_path,
                    n_snps=hap_full.shape[1],
                    snv_matrix_path=args.snv_matrix,
                )
            except (ValueError, OSError) as exc:
                true_hap = None
                print(f"[Warn] failed to read gt-file for SWER ({exc}); skipping SWER")
            if true_hap is not None and true_hap.shape == hap_full.shape:
                swer_full = SWER(hap_full, true_hap)
                print(f"[Final] SWER = {swer_full:.10f}")
            elif true_hap is not None:
                print(f"[Warn] gt-file shape {true_hap.shape} != "
                      f"rec_hap shape {hap_full.shape}, skipping SWER")
    else:
        print("[Final] SWER skipped (--gt-file not provided)")

    summary_path = savepath.with_suffix(".txt")
    with summary_path.open("w", encoding="utf-8") as f:
        f.write(f"MEC={mec_full}\n")
        f.write(f"nblocks={nblocks}\n")
        if swer_full is not None:
            f.write(f"SWER={swer_full:.10f}\n")
    print(f"[Save] summary saved to {summary_path}")

    results_txt_path = output_root / f"{datapath.stem}_results.txt"
    with results_txt_path.open("w", encoding="utf-8") as f:
        f.write(f"# Sparse Haplo RL Results\n")
        f.write(f"# SNV Matrix: {datapath}\n")
        f.write(f"# Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Ploidy: {args.num_hap}\n")
        f.write(f"# Total Chunks: {len(chunk_mecs)}\n")
        f.write("\n[Chunk Results]\n")
        for idx, mec in enumerate(chunk_mecs, start=1):
            f.write(f"chunk_{idx:03d}  MEC={mec:.3f}\n")
        f.write("\n[Final Results]\n")
        f.write(f"MEC={mec_full}\n")
        f.write(f"nblocks={nblocks}\n")
        if swer_full is not None:
            f.write(f"SWER={swer_full:.10f}\n")
        if resource_stats:
            f.write("\n[Resource Usage]\n")
            f.write(f"wall_time_sec={resource_stats['wall_time_sec']:.3f}\n")
            f.write(f"peak_host_ram_rss_mb={resource_stats['peak_host_ram_rss_mb']:.2f}\n")
            f.write(f"peak_host_ram_pss_mb={resource_stats['peak_host_ram_pss_mb']:.2f}\n")
            if resource_stats.get("peak_gpu_vram_per_gpu_mb") is not None:
                f.write(f"peak_gpu_vram_per_gpu_mb={resource_stats['peak_gpu_vram_per_gpu_mb']:.2f}\n")
                f.write(f"peak_gpu_vram_total_mb={resource_stats['peak_gpu_vram_total_mb']:.2f}\n")
                f.write(f"max_active_gpus={resource_stats['max_active_gpus']}\n")
    print(f"[Save] detailed results saved to {results_txt_path}")

    # Optional: APPEND this run's final whole-chromosome MEC/SWER to a shared
    # file so multiple runs (e.g. multi-run shell scripts, 5 runs) collect in one place,
    # making it trivial to spot the best (lowest-MEC) assembly across runs.
    if args.res_file:
        res_path = Path(args.res_file).expanduser().resolve()
        res_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not res_path.exists()
        swer_str = f"{swer_full:.10f}" if swer_full is not None else "NA"
        with res_path.open("a", encoding="utf-8") as f:
            if write_header:
                f.write("output_dir\tMEC\tSWER\tnblocks\n")
            f.write(f"{args.output_dir}\t{mec_full}\t{swer_str}\t{nblocks}\n")
        print(f"[Save] appended final MEC/SWER to shared file: {res_path}")


if __name__ == "__main__":
    main()
