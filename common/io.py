"""SNV-matrix I/O shared by diploid and polyploid pipelines.

All functions are pure numpy and avoid importing torch so that this module
can be used in lightweight worker processes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def _is_sparse_matrix_text(lines: Sequence[str]) -> bool:
    if not lines:
        raise ValueError("SNV matrix txt is empty.")

    first = lines[0].strip()
    first_tokens = first.split()
    if any("," in tok for tok in first_tokens):
        return True

    if len(first_tokens) == 1 and first_tokens[0].isdigit():
        for probe in lines[1: min(len(lines), 8)]:
            probe_tokens = probe.strip().split()
            if any("," in tok for tok in probe_tokens):
                return True
    return False


def _load_sparse_snv(lines: Sequence[str]) -> np.ndarray:
    n_snv = int(lines[0].strip())
    rows: list[int] = []
    cols: list[int] = []
    vals: list[int] = []

    read_id = 0
    for line in lines[1:]:
        line = line.strip()
        if not line:
            read_id += 1
            continue
        for token in line.split():
            snv_idx_str, val_str = token.split(",")
            rows.append(read_id)
            cols.append(int(snv_idx_str))
            vals.append(int(val_str))
        read_id += 1

    n_reads = read_id
    mat = np.zeros((n_reads, n_snv), dtype=np.int8)
    if rows:
        col_arr = np.asarray(cols, dtype=np.int64)
        if col_arr.max(initial=-1) >= n_snv:
            # Some generators store SNP positions as 1..n; convert to 0..n-1.
            if col_arr.min(initial=0) >= 1 and col_arr.max(initial=-1) <= n_snv:
                col_arr = col_arr - 1
            else:
                raise ValueError(f"Sparse SNV indices out of range [0, {n_snv - 1}] in input text.")
        mat[np.asarray(rows, dtype=np.int64), col_arr] = np.asarray(vals, dtype=np.int8)
    return mat


def _load_dense_snv(lines: Sequence[str]) -> np.ndarray:
    rows: list[list[int]] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        rows.append([int(tok) for tok in line.split()])
    if not rows:
        raise ValueError("Dense SNV matrix txt has no data rows.")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError("Dense SNV matrix has inconsistent row widths.")
    return np.asarray(rows, dtype=np.int16)


def load_snv_matrix(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"SNV matrix file not found: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    if _is_sparse_matrix_text(lines):
        return _load_sparse_snv(lines)
    return _load_dense_snv(lines)


def chunk_data(
    snv_matrix_or_path: "np.ndarray | str | Path",
    chunk_size: int = 250,
    overlap_frac: float = 0.2,
) -> list[tuple[int, np.ndarray]]:
    """Split a SNV matrix into overlapping chunks for large-scale assembly.

    Returns list of (start_snp_idx, snv_submatrix) tuples. Only reads covering
    at least one SNP in the chunk are retained.
    """
    if isinstance(snv_matrix_or_path, (str, Path)):
        snv_matrix = load_snv_matrix(snv_matrix_or_path)
    else:
        snv_matrix = np.asarray(snv_matrix_or_path)

    n_reads, n_snps = snv_matrix.shape
    chunk_overlap = int(chunk_size * overlap_frac)
    step = chunk_size - chunk_overlap

    chunks: list[tuple[int, np.ndarray]] = []
    for start in range(0, n_snps, step):
        end = min(start + chunk_size, n_snps)
        chunk_mat = snv_matrix[:, start:end]
        keep = np.sum(chunk_mat != 0, axis=1) > 0
        if np.any(keep):
            chunks.append((start, chunk_mat[keep]))

    return chunks
