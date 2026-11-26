from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from common.io import load_snv_matrix
from common.graph_utils import _filter_informative_reads


def _enumerate_dosage_states(K: int) -> np.ndarray:
    """Enumerate all dosage states (d1,d2,d3,d4) with sum(d)=K."""
    states = []
    for d1 in range(K + 1):
        for d2 in range(K + 1 - d1):
            for d3 in range(K + 1 - d1 - d2):
                d4 = K - d1 - d2 - d3
                states.append([d1, d2, d3, d4])
    return np.array(states, dtype=np.float32)


def _compute_dosage_posterior(
    snv_matrix: np.ndarray,
    num_hap: int,
    eps_min: float = 1e-4,
    eps_max: float = 0.01,
    eps_default: float = 1e-3,
) -> tuple[np.ndarray, float]:
    """
    Estimate the per-SNP dosage posterior from the SNV matrix alone.

    Returns
    -------
    Dbar : [n_snps, 4] posterior-mean allele fraction per SNP, used as the
        Dirichlet prior in the per-haplotype likelihood context.
    epsilon_hat : estimated sequencing error rate used by the emission model.
    """
    n_snps = snv_matrix.shape[1]
    allele_counts = np.zeros((n_snps, 4), dtype=np.float32)
    for b in range(4):
        allele_counts[:, b] = (snv_matrix == (b + 1)).sum(axis=0).astype(np.float32)
    coverage = allele_counts.sum(axis=1)

    K = num_hap
    states = _enumerate_dosage_states(K)

    # Estimate epsilon using best dosage under eps=0
    theta0 = states / K
    log_theta0 = np.log(theta0 + 1e-12)
    log_post = (allele_counts[:, None, :] * log_theta0[None, :, :]).sum(axis=2)
    best_idx = log_post.argmax(axis=1)
    best_theta = theta0[best_idx]

    expected = coverage[:, None] * best_theta
    # Conservative: only count 3rd and 4th allele excess as error signal
    # to avoid treating sampling variance as sequencing error
    sorted_counts = np.sort(allele_counts, axis=1)  # ascending
    sorted_expected = np.sort(expected, axis=1)
    residual_3rd_4th = np.maximum(0.0, sorted_counts[:, :2] - sorted_expected[:, :2]).sum()
    total_cov = float(coverage.sum())

    if residual_3rd_4th > 0.0 and total_cov > 0.0:
        eps_hat = float(np.clip(residual_3rd_4th / total_cov, eps_min, eps_max))
    else:
        eps_hat = float(eps_default)
    # Further cap: don't let estimated error exceed 2x default unless strong evidence
    if eps_hat > 2.0 * eps_default:
        # Use median per-SNP residual rate for robustness
        per_snp_residual = np.maximum(0.0, allele_counts - expected).sum(axis=1) / np.maximum(coverage, 1.0)
        eps_hat = float(np.clip(np.median(per_snp_residual), eps_min, eps_max))

    # Compute posterior with estimated epsilon
    theta = (1.0 - eps_hat) * states / K + eps_hat * (1.0 - states / K) / 3.0
    log_theta = np.log(theta + 1e-12)
    log_post = (allele_counts[:, None, :] * log_theta[None, :, :]).sum(axis=2)

    log_post_max = log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post - log_post_max)
    post = post / (post.sum(axis=1, keepdims=True) + 1e-12)

    Dbar = (post[:, :, None] * (states[None, :, :] / K)).sum(axis=1)  # [n_snps, 4]

    return Dbar, eps_hat


@dataclass
class PolyploidReadGraph:
    """Read overlap graph with correlation statistics for polyploid assembly."""

    snv_matrix: np.ndarray  # [m, n_snps], int16
    read_indices: np.ndarray  # [m], int64
    adjacency: np.ndarray  # [m, m], bool
    corr: np.ndarray  # [m, m], float32
    Dbar: np.ndarray  # [n_snps, 4], float32
    epsilon_hat: float = 1e-3

    def to_torch(self, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        device = torch.device(device)
        return {
            "snv_matrix": torch.as_tensor(self.snv_matrix, dtype=torch.long, device=device),
            "adj": torch.as_tensor(self.adjacency, dtype=torch.bool, device=device),
            "corr": torch.as_tensor(self.corr, dtype=torch.float32, device=device),
            "read_indices": torch.as_tensor(self.read_indices, dtype=torch.long, device=device),
            "Dbar": torch.as_tensor(self.Dbar, dtype=torch.float32, device=device),
        }


def _compute_overlap_corr(
    snv_matrix: np.ndarray,
    min_overlap: int,
    corr_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute overlap and correlation matrices."""
    m = snv_matrix.shape[0]
    valid = (snv_matrix != 0).astype(np.int16)
    overlap = valid @ valid.T  # [m, m]

    similar = np.zeros((m, m), dtype=np.int32)
    for a in (1, 2, 3, 4):
        mask = (snv_matrix == a).astype(np.int32)
        similar += mask @ mask.T

    dissimilar = overlap - similar
    corr = np.zeros((m, m), dtype=np.float32)
    ov_mask = overlap >= max(min_overlap, 1)
    corr[ov_mask] = ((similar[ov_mask] - dissimilar[ov_mask]) / (overlap[ov_mask] + 1e-8)).astype(np.float32)

    np.fill_diagonal(overlap, 0)
    np.fill_diagonal(corr, 0.0)
    adjacency = overlap >= max(min_overlap, 1)
    if corr_threshold > 0:
        adjacency = adjacency & (np.abs(corr) >= float(corr_threshold))
    np.fill_diagonal(adjacency, True)  # self-loop
    return overlap.astype(np.int32), corr, adjacency


def build_polyploid_read_graph(
    snv_matrix_or_path: np.ndarray | str | Path,
    *,
    num_hap: int = 4,
    min_overlap: int = 2,
    corr_threshold: float = 0.0,
    min_read_covered_snps: int = 2,
    estimated_error_min: float = 1e-4,
    estimated_error_max: float = 0.01,
    estimated_error_default: float = 1e-3,
) -> PolyploidReadGraph:
    """Build a read overlap graph with correlation statistics for polyploid RL."""
    if isinstance(snv_matrix_or_path, (str, Path)):
        snv_matrix = load_snv_matrix(snv_matrix_or_path)
    else:
        snv_matrix = np.asarray(snv_matrix_or_path)

    snv_matrix, read_indices = _filter_informative_reads(
        snv_matrix,
        min_read_covered_snps=min_read_covered_snps,
    )
    overlap, corr, adjacency = _compute_overlap_corr(
        snv_matrix,
        min_overlap=min_overlap,
        corr_threshold=corr_threshold,
    )

    Dbar, eps_hat = _compute_dosage_posterior(
        snv_matrix,
        num_hap=num_hap,
        eps_min=estimated_error_min,
        eps_max=estimated_error_max,
        eps_default=estimated_error_default,
    )

    return PolyploidReadGraph(
        snv_matrix=snv_matrix.astype(np.int16),
        read_indices=read_indices.astype(np.int64),
        adjacency=adjacency.astype(bool),
        corr=corr.astype(np.float32),
        Dbar=Dbar.astype(np.float32),
        epsilon_hat=float(eps_hat),
    )
