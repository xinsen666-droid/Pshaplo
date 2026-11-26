from __future__ import annotations

"""Per-read hand-crafted features fused into the RL node encoder.

Always (4-d):
    degree      overlap-graph degree, self-loops excluded
    snp_start   first covered SNP column (0-based)
    snp_end     last covered SNP column (0-based)
    coverage    fraction of SNP columns with a called base

K >= 3 adds:
    dosage_conf mean over covered SNPs of max_a Dbar[s, a]

Each graph is column-standardized (z-score).
"""

import numpy as np


def handcrafted_feat_dim(num_hap: int) -> int:
    """4 for diploid; 5 when dosage confidence is included (K >= 3)."""
    return 5 if int(num_hap) >= 3 else 4


def compute_handcrafted_features(
    snv_matrix: np.ndarray,
    adj_no_self: np.ndarray,
    Dbar: np.ndarray | None = None,
    include_dosage: bool = False,
) -> np.ndarray:
    """Return standardized [n_reads, feat_dim] features for one overlap graph."""
    snv = np.asarray(snv_matrix)
    adj = np.asarray(adj_no_self)
    n, n_snps = snv.shape
    valid = snv != 0
    any_valid = valid.any(axis=1)
    covered_cnt = valid.sum(axis=1).astype(np.float32)

    degree = adj.astype(np.float32, copy=False).sum(axis=1).astype(np.float32)

    if n_snps == 0:
        start = np.zeros(n, dtype=np.float32)
        end = np.zeros(n, dtype=np.float32)
        coverage = np.zeros(n, dtype=np.float32)
    else:
        first = valid.argmax(axis=1)
        last = (n_snps - 1) - valid[:, ::-1].argmax(axis=1)
        start = np.where(any_valid, first, 0).astype(np.float32)
        end = np.where(any_valid, last, 0).astype(np.float32)
        coverage = covered_cnt / float(n_snps)

    cols = [degree, start, end, coverage]
    if include_dosage:
        if Dbar is None or n_snps == 0:
            dosage = np.zeros(n, dtype=np.float32)
        else:
            max_dbar = np.max(np.asarray(Dbar, dtype=np.float32), axis=-1)
            covered_sum = (valid.astype(np.float32) * max_dbar[None, :]).sum(axis=1)
            dosage = covered_sum / np.maximum(covered_cnt, 1.0)
            dosage = np.where(any_valid, dosage, 0.0).astype(np.float32)
        cols.append(dosage)

    feats = np.stack(cols, axis=1).astype(np.float32, copy=False)
    mean = feats.mean(axis=0, keepdims=True)
    std = feats.std(axis=0, keepdims=True)
    return (feats - mean) / (std + 1e-6)
