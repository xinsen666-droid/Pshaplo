from __future__ import annotations

"""
Common utility functions for haplotype assembly RL project.
"""

import os
import random
from pathlib import Path
from typing import Sequence, Tuple, List

import numpy as np
import torch

from .runtime import ALLOW_TF32, DETERMINISTIC


# ============================================================================
# Node Ordering Modes
# ============================================================================

NODE_ORDER_MODES = frozenset(["random", "degree", "confidence", "hybrid"])


# ============================================================================
# Reproducibility Utilities
# ============================================================================

def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_runtime(deterministic: bool = DETERMINISTIC, allow_tf32: bool = ALLOW_TF32) -> None:
    """
    Configure PyTorch runtime for reproducibility.

    Args:
        deterministic: Enable deterministic algorithms (slower but reproducible).
        allow_tf32: Allow TensorFloat-32 (faster but less reproducible).
    """
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic

    # TF32 settings
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)

    # Float32 matmul precision
    try:
        torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    except Exception:
        pass

    # Deterministic algorithms
    try:
        torch.use_deterministic_algorithms(bool(deterministic), warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(bool(deterministic))


# ============================================================================
# File Discovery Utilities
# ============================================================================

def discover_snv_matrix_file(sim_dir: Path, hap_name: str) -> Path:
    """
    Discover SNV matrix file in a simulation directory.

    Args:
        sim_dir: Simulation output directory.
        hap_name: Haplotype name (used for expected filename).

    Returns:
        Path to the SNV matrix file.

    Raises:
        FileNotFoundError: If no SNV matrix file is found.
        RuntimeError: If multiple SNV matrix files are found.
    """
    # expected = sim_dir / f"{hap_name}_SNV_matrix.txt"
    expected = sim_dir / f"{hap_name}_SNV_matrix.txt"
    if expected.exists():
        return expected.resolve()

    matches = sorted(sim_dir.glob("*_SNV_matrix.txt"))
    if not matches:
        raise FileNotFoundError(f"No *_SNV_matrix.txt found under: {sim_dir}")
    if len(matches) == 1:
        return matches[0].resolve()
    raise RuntimeError(f"Multiple SNV matrix files found under {sim_dir}: {[m.name for m in matches]}")


def resolve_experiment_groups(data_root: Path, haplotype_prefix: str,
                              haplotype_count: int) -> List[Tuple[str, Path]]:
    """
    Resolve the single simulated dataset for each haplotype file.

    Layout (exactly ONE simulated dataset per haplotype file, flat — the SNV
    matrix sits directly in the iter directory, no simulation_output subdir):
        <data_root>/<haplotype_prefix><i>/<haplotype_prefix><i>_SNV_matrix.txt

    The caller runs algo_runs training runs on that single dataset.

    Args:
        data_root: Root directory containing haplotype data.
        haplotype_prefix: Prefix for haplotype directory names.
        haplotype_count: Number of haplotype files.

    Returns:
        List of (haplotype_name, snv_matrix_path) tuples, one per file.
    """
    if not data_root.exists():
        raise FileNotFoundError(f"--data-root does not exist: {data_root}")

    groups: List[Tuple[str, Path]] = []
    start_idx = 1  # include the first haplotype file (iter1)
    for hap_idx in range(start_idx, haplotype_count + 1):
        hap_name = f"{haplotype_prefix}{hap_idx}"
        hap_dir = data_root / hap_name
        if not hap_dir.exists():
            raise FileNotFoundError(f"Haplotype directory not found: {hap_dir}")
        snv_path = discover_snv_matrix_file(hap_dir, hap_name=hap_name)
        groups.append((hap_name, snv_path))

    return groups


# ============================================================================
# Formatting Utilities
# ============================================================================

def format_float_list(values: List[float]) -> str:
    """Format a list of floats as a bracketed string."""
    return "[" + ", ".join(f"{v:.2f}" for v in values) + "]"


def format_hap_counts(hap_counts: np.ndarray) -> str:
    """Format haplotype read counts as a bracketed string."""
    return "[" + ",".join(str(int(x)) for x in hap_counts.tolist()) + "]"


# ============================================================================
# Matrix I/O Utilities
# ============================================================================

def save_matrix_txt(path: Path, mat: np.ndarray) -> None:
    """Save a numpy matrix as a space-separated text file."""
    with path.open("w", encoding="utf-8") as f:
        for row in mat:
            f.write(" ".join(str(int(x)) for x in row.tolist()) + "\n")


def save_best_assignment_txt(
    path: Path,
    source_path: str,
    read_indices: np.ndarray,
    labels: np.ndarray,
    mec: float,
    num_hap: int,
) -> None:
    """
    Save best read-to-haplotype assignment to a text file.

    Args:
        path: Output file path.
        source_path: Original SNV matrix path.
        read_indices: Indices of reads (referring to original SNV matrix rows).
        labels: Haplotype labels for each read.
        mec: MEC score.
        num_hap: Number of haplotypes.
    """
    read_indices = np.asarray(read_indices, dtype=np.int64).ravel()
    labels = np.asarray(labels, dtype=np.int64).ravel()

    if read_indices.shape[0] != labels.shape[0]:
        raise ValueError("read_indices and labels size mismatch while saving best assignment.")

    with path.open("w", encoding="utf-8") as f:
        f.write("# Best MEC read-to-haplotype assignment\n")
        f.write(f"# source_snv_matrix: {source_path}\n")
        f.write(f"# best_mec: {float(mec):.2f}\n")
        f.write(
            f"# informative_reads: {read_indices.shape[0]} "
            "(indices refer to rows in original SNV matrix file)\n"
        )
        f.write("filtered_read_idx\toriginal_read_idx\thap_label\n")

        for filtered_idx, (orig_idx, hap_label) in enumerate(zip(read_indices.tolist(), labels.tolist())):
            f.write(f"{filtered_idx}\t{orig_idx}\t{hap_label}\n")

        f.write("\n")
        for hap in range(num_hap):
            hap_reads = read_indices[labels == hap].tolist()
            f.write(f"haplotype_{hap}_read_indices=[{','.join(str(int(x)) for x in hap_reads)}]\n")


# ============================================================================
# Experiment Results Saving
# ============================================================================

def select_best_mec_swer_index(
    mec_list,
    swer_list=None,
) -> int:
    """
    Select the index of the "best" simulation among N runs of the same
    haplotype file. Hierarchical rule:
      1) Lowest MEC wins.
      2) Among tied-lowest MEC, lowest SWER wins (tie-break).
      3) If SWER unavailable or also tied, return the first tied index.
    """
    mec_arr = np.asarray(mec_list, dtype=np.float64)
    if mec_arr.size == 0:
        raise ValueError("Empty MEC list.")
    min_mec = mec_arr.min()
    tied = np.where(mec_arr == min_mec)[0]
    if (
        swer_list is None
        or len(swer_list) != len(mec_list)
        or tied.size == 1
    ):
        return int(tied[0])
    swer_arr = np.asarray(swer_list, dtype=np.float64)
    # Among tied-lowest MEC, np.argmin returns the first tied-lowest SWER
    # (deterministic, matches np.argmin tie-break convention).
    return int(tied[int(np.argmin(swer_arr[tied]))])


def save_experiment_results_txt(
    path: Path,
    experiment_tag: str,
    round_results: list[dict],
    overall_mec_mean: float | None = None,
    overall_mec_std: float | None = None,
    overall_swer_mean: float | None = None,
    overall_swer_std: float | None = None,
    num_hap: int | None = None,
) -> None:
    """
    Save per-SNV-matrix training results into a structured text file.

    Args:
        path: Output file path (e.g., output_dir / "results.txt").
        experiment_tag: Prefix/tag for this experiment (e.g., "2_human_80x").
        round_results: List of dicts, each with keys:
            - "round_name": str
            - "mec_list": list[float]  (best MEC per simulation)
            - "swer_list": list[float] (best SWER per simulation, optional)
        overall_*: Aggregated statistics across all iterations.
        num_hap: Ploidy (optional, written as metadata).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    from datetime import datetime

    lines: list[str] = []
    lines.append(f"# Experiment Results: {experiment_tag}")
    lines.append(f"# Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if num_hap is not None:
        lines.append(f"# Ploidy: {num_hap}")
    lines.append("")

    for r in round_results:
        round_name = r["round_name"]
        mec_list = r.get("mec_list", [])
        swer_list = r.get("swer_list", [])
        lines.append(f"[{round_name}]")
        for run_idx, mec in enumerate(mec_list, start=1):
            if run_idx - 1 < len(swer_list):
                swer = swer_list[run_idx - 1]
                lines.append(f"run_{run_idx:02d}  MEC={mec:.3f}  SWER={swer:.6f}")
            else:
                lines.append(f"run_{run_idx:02d}  MEC={mec:.3f}")

        if mec_list:
            # Best run = lowest MEC, tie-broken by lowest SWER when MECs tie.
            best_idx = select_best_mec_swer_index(
                mec_list,
                swer_list if (swer_list and len(swer_list) == len(mec_list)) else None,
            )
            best_mec = mec_list[best_idx]
            best_swer = swer_list[best_idx] if best_idx < len(swer_list) else None
            if best_swer is not None:
                lines.append(f"Best MEC: {best_mec:.3f}, Corresponding SWER: {best_swer:.6f}")
            else:
                lines.append(f"Best MEC: {best_mec:.3f}")
            lines.append(
                f"Average MEC: {np.mean(mec_list):.3f} +/- {np.std(mec_list):.3f}"
            )
            if swer_list:
                lines.append(
                    f"Average SWER: {np.mean(swer_list):.3f} +/- {np.std(swer_list):.3f}"
                )
        lines.append("")

    if overall_mec_mean is not None:
        lines.append("[Overall]")
        lines.append(
            f"Average MEC across all iterations: {overall_mec_mean:.3f} +/- {overall_mec_std:.3f}"
        )
        if overall_swer_mean is not None:
            lines.append(
                f"Average SWER across all iterations: {overall_swer_mean:.3f} +/- {overall_swer_std:.3f}"
            )
        lines.append("")

    with path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================================
# Validation Utilities
# ============================================================================

def validate_args(args: dict) -> None:
    """
    Validate training arguments.

    Args:
        args: Dictionary of argument values.

    Raises:
        ValueError: If any argument is invalid.
    """
    if args.get("num_hap", 2) < 2:
        raise ValueError("--num-hap must be >= 2.")

    if not (0.0 <= args.get("degree_first_prob", 0.6) <= 1.0):
        raise ValueError("--degree-first-prob must be in [0, 1].")

    if args.get("haplotype_count", 1) < 1:
        raise ValueError("--haplotype-count must be >= 1.")

    if args.get("critic_huber_beta", 1.0) < 0.0:
        raise ValueError("--critic-huber-beta must be >= 0.")

    valid_modes = args.get("valid_node_order_modes")
    mode = args.get("node_order_mode")
    if valid_modes is not None and mode is not None and mode not in valid_modes:
        raise ValueError(
            f"--node-order-mode must be one of {sorted(valid_modes)}, got {mode!r}."
        )


# ============================================================================
# Device Utilities
# ============================================================================

def get_device(device_str: str) -> torch.device:
    """
    Get torch device from string.

    Args:
        device_str: Device string (e.g., "cuda", "cuda:0", "cpu").

    Returns:
        torch.device object.
    """
    if torch.cuda.is_available() and device_str.startswith("cuda"):
        device = torch.device(device_str)
        # Pin this process to its GPU before the first allocation. Otherwise
        # CUDA lazily initializes device 0, and a worker that later calls
        # set_device still keeps a context (and a competing launch stream)
        # on GPU 0. That extra context is what turns shared-GPU scheduling
        # latency into a per-epoch stall. Does not change numerics.
        torch.cuda.set_device(device)
        return device
    return torch.device("cpu")


# ============================================================================
# Seed / Runtime Policy (shared by all run_*.py entry points)
# ============================================================================

def str2bool(v) -> bool:
    """Parse a CLI boolean so that `--set_seed`, `--set_seed True` and
    `--set_seed False` all work."""
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "t", "yes", "y", "1"):
        return True
    if s in ("false", "f", "no", "n", "0"):
        return False
    raise ValueError(f"Boolean value expected, got {v!r}")


def apply_seed_and_runtime(set_seed_flag: bool, seed: int, verbose: bool = True) -> None:
    """Single source of truth for the seed / TF32 / determinism policy used by
    every entry point:

      * default (set_seed_flag=False): TF32 ON + non-deterministic + NO fixed
        seed -> random & fast (NOT reproducible), matching XHap/DeepHapNet's
        default behaviour.
      * set_seed_flag=True: fixed seed + TF32 OFF + deterministic algorithms
        -> fully reproducible.

    `verbose=False` suppresses the [Init] print (used inside multiprocessing
    workers so each chunk does not spam the log).
    """
    if set_seed_flag:
        configure_runtime(deterministic=True, allow_tf32=False)
        set_seed(int(seed))
        if verbose:
            print(f"[Init] set_seed=ON: seed={seed}, TF32 OFF, deterministic (reproducible)")
    else:
        configure_runtime(deterministic=False, allow_tf32=True)
        if verbose:
            print("[Init] set_seed=OFF: random init, TF32 ON, fast (NOT reproducible)")
