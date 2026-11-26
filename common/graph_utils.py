"""Graph-building helpers shared by diploid and polyploid pipelines."""
from __future__ import annotations

import numpy as np


def _filter_informative_reads(
    snv_matrix: np.ndarray,
    min_read_covered_snps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep reads whose covered-SNP count is >= min_read_covered_snps.

    Returns (filtered_matrix, kept_indices_into_original).
    """
    keep = np.sum(snv_matrix != 0, axis=1) >= max(int(min_read_covered_snps), 1)
    idx = np.nonzero(keep)[0]
    if idx.size == 0:
        raise ValueError(
            "No informative reads remain after filtering "
            f"(need >={max(int(min_read_covered_snps), 1)} covered SNPs per read)."
        )
    return snv_matrix[keep], idx
