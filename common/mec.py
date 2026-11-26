from __future__ import annotations

from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any, Callable

import numpy as np


def acgt_count(submatrix: np.ndarray) -> np.ndarray:
    """
    XHap helper.py-compatible per-SNP nucleotide counts for values in {1,2,3,4}.
    """
    mat = np.asarray(submatrix)
    out = np.zeros((mat.shape[1], 4), dtype=np.int64)
    for i in range(4):
        out[:, i] = (mat == (i + 1)).sum(axis=0)
    return out


def snv_to_haplotype_matrix(
    snv_matrix: np.ndarray,
    labels: np.ndarray,
    num_hap: int = 2,
) -> np.ndarray:
    """
    XHap-consistent haplotype reconstruction:
    1) cluster reads by labels
    2) per cluster, per SNP, take majority base (1..4)
    3) for positions uncovered in a cluster, use global majority at that SNP
    """
    if num_hap < 2:
        raise ValueError("num_hap must be >= 2.")

    snv = np.asarray(snv_matrix)
    origin = np.asarray(labels).astype(np.int64).ravel()
    if snv.shape[0] != origin.shape[0]:
        raise ValueError("Labels and SNV matrix row counts do not match.")

    origin_val = np.unique(origin)
    accepted_val = np.arange(num_hap)
    if np.any(np.intersect1d(origin_val, accepted_val) != origin_val):
        raise ValueError(f"Invalid haplotype label values (expected in [0, {num_hap - 1}]).")

    n_snps = snv.shape[1]
    hap_matrix = np.zeros((num_hap, n_snps), dtype=np.int16)
    global_counts = acgt_count(snv)

    for h in range(num_hap):
        reads_h = snv[origin == h]
        h_stats = np.zeros((n_snps, 4), dtype=np.int64)
        if reads_h.size > 0:
            h_stats = acgt_count(reads_h)

        # Majority base in each SNP column.
        hap_matrix[h, :] = (np.argmax(h_stats, axis=1) + 1).astype(np.int16)

        # For uncovered positions in this cluster, fallback to global majority.
        uncov_pos = np.where(np.sum(h_stats, axis=1) == 0)[0]
        for j in uncov_pos:
            col_counts = global_counts[j, :]
            base_max = np.flatnonzero(col_counts == np.max(col_counts)) + 1  # 1-based
            if base_max.size == 1:
                hap_matrix[h, j] = int(base_max[0])
            else:
                hap_matrix[h, j] = int(np.random.choice(base_max))

    return hap_matrix


def hamming_ignore_zeros(read: np.ndarray, hap: np.ndarray) -> int:
    read = np.asarray(read).ravel()
    hap = np.asarray(hap).ravel()
    if read.shape != hap.shape:
        raise ValueError("Read and haplotype must have same shape.")
    mask = read != 0
    if not np.any(mask):
        return 0
    return int(np.sum(read[mask] != hap[mask]))


def mec_score(snv_matrix: np.ndarray, hap_matrix: np.ndarray) -> int:
    """
    MEC = sum_i min_k HD(read_i, hap_k), where HD ignores zero entries in read_i.
    """
    snv = np.asarray(snv_matrix)
    hap = np.asarray(hap_matrix)
    if snv.shape[1] != hap.shape[1]:
        raise ValueError("SNP dimensions do not match between SNV matrix and haplotypes.")

    total = 0
    for read in snv:
        total += min(hamming_ignore_zeros(read, h) for h in hap)
    return int(total)


def compute_mec_from_assignment(
    snv_matrix: np.ndarray,
    assignment: np.ndarray,
    read_indices: np.ndarray | None = None,
    num_hap: int = 2,
) -> tuple[int, np.ndarray]:
    """
    Compute MEC from read-to-haplotype assignment.
    If read_indices is None, follows XHap preprocessing and keeps reads with coverage > 1.
    Returns (mec, hap_matrix).
    """
    snv = np.asarray(snv_matrix)
    if read_indices is None:
        read_indices = np.where(np.sum(snv != 0, axis=1) > 1)[0]
    read_indices = np.asarray(read_indices, dtype=np.int64)

    labels = np.asarray(assignment).astype(np.int64).ravel()
    if read_indices.shape[0] != labels.shape[0]:
        raise ValueError(f"Read count mismatch: {read_indices.shape[0]} vs {labels.shape[0]}")

    snv_sub = snv[read_indices]
    hap = snv_to_haplotype_matrix(
        snv_matrix=snv_sub,
        labels=labels,
        num_hap=num_hap,
    )
    mec = mec_score(snv_sub, hap)
    return mec, hap


# Compatibility aliases with XHap/DeepHapNet-style naming.
SNVtoHap = snv_to_haplotype_matrix
MEC = mec_score


def best_match(rec_hap: np.ndarray, new_hap: np.ndarray) -> np.ndarray:
    """
    Find best permutation to align new_hap with rec_hap using Hamming distance.
    Used for stitching haplotype chunks in the overlap region.

    Returns permutation indices (length num_hap).
    """
    if rec_hap.shape != new_hap.shape:
        raise ValueError("Input arguments should have the same shape.")

    n_hap = rec_hap.shape[0]
    from itertools import permutations

    distance_table = np.zeros((n_hap, n_hap), dtype=int)
    for i, rh in enumerate(rec_hap):
        for j, nh in enumerate(new_hap):
            distance_table[i, j] = hamming_ignore_zeros(rh, nh)

    min_distance = np.inf
    best_matching = tuple(range(n_hap))
    for matching in permutations(range(n_hap)):
        count = sum(distance_table[i, matching[i]] for i in range(n_hap))
        if count < min_distance:
            min_distance = count
            best_matching = matching

    return np.array(best_matching, dtype=np.int64)


@dataclass
class MECResult:
    mec: int
    haplotypes: np.ndarray
    hap_counts: np.ndarray

    @property
    def hap0_reads(self) -> int:
        return int(self.hap_counts[0]) if self.hap_counts.size >= 1 else 0

    @property
    def hap1_reads(self) -> int:
        return int(self.hap_counts[1]) if self.hap_counts.size >= 2 else 0


class MECEvaluator:
    """
    Unified evaluator for this project.

    Default behavior is XHap-consistent and self-contained (no external file needed).
    Optional evaluator_path can be used only for cross-checking old scripts.
    """

    def __init__(
        self,
        evaluator_path: str | None = None,
        num_hap: int = 2,
    ):
        if num_hap < 2:
            raise ValueError("num_hap must be >= 2.")
        self.evaluator_path = evaluator_path
        self.num_hap = int(num_hap)
        self.external_fn: Callable[..., Any] | None = None
        if evaluator_path:
            self.external_fn = self._load_external(Path(evaluator_path))

    @staticmethod
    def _load_external(path: Path) -> Callable[..., Any] | None:
        if not path.exists():
            raise FileNotFoundError(f"mec_evaluator.py not found: {path}")

        spec = spec_from_file_location("external_mec_evaluator", str(path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot import external MEC evaluator from: {path}")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)

        for fn_name in (
            "compute_MEC_from_assignment",
            "compute_mec_and_haplotypes",
            "evaluate_assignment",
            "evaluate",
            "compute_mec",
            "MEC",
        ):
            fn = getattr(module, fn_name, None)
            if callable(fn):
                return fn
        return None

    @staticmethod
    def _call_external(fn: Callable[..., Any], snv_matrix: np.ndarray, labels: np.ndarray) -> Any:
        trials = (
            {"SNV_matrix": snv_matrix, "assignment": labels},
            {"snv_matrix": snv_matrix, "labels": labels},
            {"SNV_matrix": snv_matrix, "origin": labels},
        )
        for kwargs in trials:
            try:
                return fn(**kwargs)
            except TypeError:
                continue
        # Fallback positional style
        return fn(snv_matrix, labels)

    def evaluate(self, snv_matrix: np.ndarray, labels: np.ndarray) -> MECResult:
        labels = np.asarray(labels).astype(np.int64).ravel()
        if np.any((labels < 0) | (labels >= self.num_hap)):
            raise ValueError(f"Invalid haplotype label values (expected in [0, {self.num_hap - 1}]).")
        hap_counts = np.asarray([np.sum(labels == k) for k in range(self.num_hap)], dtype=np.int64)

        if self.external_fn is not None:
            out = self._call_external(self.external_fn, snv_matrix=snv_matrix, labels=labels)
            if isinstance(out, dict):
                mec = int(out.get("mec"))
                hap = np.asarray(out.get("haplotypes", out.get("hap_matrix")))
                return MECResult(mec=mec, haplotypes=hap, hap_counts=hap_counts)
            if isinstance(out, tuple) and len(out) >= 2:
                mec = int(out[0])
                hap = np.asarray(out[1])
                return MECResult(mec=mec, haplotypes=hap, hap_counts=hap_counts)
            if np.isscalar(out):
                mec = int(out)
                hap = snv_to_haplotype_matrix(
                    snv_matrix=snv_matrix,
                    labels=labels,
                    num_hap=self.num_hap,
                )
                return MECResult(mec=mec, haplotypes=hap, hap_counts=hap_counts)

        hap = snv_to_haplotype_matrix(
            snv_matrix=snv_matrix,
            labels=labels,
            num_hap=self.num_hap,
        )
        mec = mec_score(snv_matrix, hap)
        return MECResult(mec=mec, haplotypes=hap, hap_counts=hap_counts)
