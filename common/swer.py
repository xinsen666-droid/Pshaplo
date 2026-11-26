from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import permutations, product
from pathlib import Path
from typing import List, Optional

import numpy as np

from .mec import snv_to_haplotype_matrix
from .io import load_snv_matrix


def read_true_hap(gt_file: str | Path, pos_file: str | Path) -> np.ndarray:
    """
    Read ground-truth haplotypes from FASTA at SNP positions.

    This follows XHap/DeepHapNet mapping exactly:
      A->1, C->2, G->3, T->4, -->0, N/other->-1
    """
    gt_path = Path(gt_file)
    pos_path = Path(pos_file)
    if not gt_path.is_file():
        raise OSError(f"Ground truth file not found: {gt_path}")
    if not pos_path.is_file():
        raise OSError(f"SNP position file not found: {pos_path}")

    with pos_path.open("r", encoding="utf-8") as f:
        pos_str = f.readline().split()
        pos = np.array([int(ps) - 1 for ps in pos_str], dtype=np.int64)  # SNP pos file is 1-indexed

    true_hap = []
    base_int = {"A": 1, "C": 2, "G": 3, "T": 4, "-": 0, "N": -1}
    with gt_path.open("r", encoding="utf-8") as f:
        while True:
            line = f.readline()
            if not line:
                break
            if line[0] != ">":  # ignore FASTA header
                hap = np.array([base_int.get(line[p], -1) for p in pos], dtype=np.int16)
                true_hap.append(hap)
    return np.array(true_hap, dtype=np.int16)


class PermDict:
    def __init__(self, perm_vals: List[list], pos_idx: List[List], numel: Optional[int] = None):
        self.tups = perm_vals
        self.pos = pos_idx
        if numel is None:
            pos_list = [p for pl in pos_idx for p in pl]
            self.n = max(pos_list) + 1
        else:
            self.n = numel


def gen_perm(perm: PermDict):
    gen_list = [permutations(v) for v in perm.tups]
    gen_perm_tup = product(*gen_list)
    for perm_tup in gen_perm_tup:
        perm_res = np.zeros(perm.n, dtype=int)
        for tup, pos in zip(perm_tup, perm.pos):
            perm_res[np.array(pos)] = np.array(tup)
        yield perm_res


def permute_distance(perm1: PermDict, perm2: PermDict) -> int:
    if perm1.n != perm2.n:
        raise ValueError("Permutations are of different sizes.")
    res = np.inf
    for p1, p2 in product(gen_perm(perm1), gen_perm(perm2)):
        dis = np.sum(p1 != p2)
        if dis < res:
            res = dis
    return int(res)


def _swer_score_exact(recovered_haplo: np.ndarray, true_haplo: np.ndarray) -> float:
    """
    SWER/VER implementation aligned with XHap helper.py::compute_ver
    and DeepHapNet utils.py::SWER.
    """
    if np.shape(recovered_haplo) != np.shape(true_haplo):
        raise ValueError("Input arguments should have the same shape.")

    n_hap, n_snp = np.shape(true_haplo)
    if n_snp <= 1:
        raise ValueError("Haplotypes must have more than one SNP to compute vector error.")

    perm_dict_list: list[PermDict] = []
    vec_err = 0
    for j in range(n_snp):
        thap = true_haplo[:, j]
        rhap = recovered_haplo[:, j]
        perm_poss = permutations(range(n_hap))
        dis_min = np.inf
        for p_i in perm_poss:
            dis = np.sum(rhap != thap[np.array(p_i)])
            if dis == 0:
                perm_best = np.array(p_i)
                dis_min = 0
                break
            if dis < dis_min:
                dis_min = dis
                perm_best = np.array(p_i)

        unique_vals, inverse_idx = np.unique(rhap, return_inverse=True)
        pos_idx = [list(np.nonzero(inverse_idx == i)[0]) for i in range(len(unique_vals))]
        perm_tups = [list(perm_best[np.nonzero(inverse_idx == i)]) for i in range(len(unique_vals))]
        perm_dict_list.append(PermDict(perm_tups, pos_idx, n_hap))

        if j > 0:
            err = permute_distance(perm_dict_list[-2], perm_dict_list[-1])
            vec_err = vec_err + err

    res = vec_err / (n_hap * (n_snp - 1))
    if n_hap == 2:
        res = res / 2.0
    return float(res)


def swer_score(recovered_haplo: np.ndarray, true_haplo: np.ndarray) -> float:
    """Exact vector/switch error rate (XHap/DeepHapNet-compatible).

    Only the exact formula is supported; it is byte-identical to
    XHap ``compute_ver`` and DeepHapNet ``SWER`` for fair comparison.
    """
    return _swer_score_exact(recovered_haplo, true_haplo)


# Compatibility alias with DeepHapNet naming.
SWER = swer_score


def infer_truth_paths_from_snv_matrix(snv_matrix_path: str | Path) -> tuple[Path, Path]:
    """
    Infer truth files from SNV matrix path:
      .../<iter_dir>/<prefix>_SNV_matrix.txt   (flat, no simulation_output subdir)
      -> combined.fa at <iter_dir>/combined.fa
      -> SNP positions at <iter_dir>/<prefix>_SNV_pos.txt
    """
    snv_path = Path(snv_matrix_path).resolve()
    if not snv_path.is_file():
        raise FileNotFoundError(f"SNV matrix file not found: {snv_path}")

    fname = snv_path.name
    if fname.endswith("_SNV_matrix.txt"):
        prefix = fname[: -len("_SNV_matrix.txt")]
    else:
        prefix = snv_path.stem

    pos_file = snv_path.parent / f"{prefix}_SNV_pos.txt"
    combined_fa = snv_path.parent / "combined.fa"
    if not combined_fa.is_file():
        raise FileNotFoundError(f"combined.fa not found (expected): {combined_fa}")
    if not pos_file.is_file():
        raise FileNotFoundError(f"SNP position file not found (expected): {pos_file}")
    return combined_fa, pos_file


@dataclass
class SWERResult:
    swer: float
    rec_hap: np.ndarray
    true_hap: np.ndarray
    combined_fa: Path
    snv_pos: Path


class SWEREvaluator:
    def __init__(
        self,
        combined_fa: str | Path,
        snv_pos: str | Path,
        num_hap: int | None = None,
    ):
        self.combined_fa = Path(combined_fa).resolve()
        self.snv_pos = Path(snv_pos).resolve()
        self.true_hap = read_true_hap(self.combined_fa, self.snv_pos)

        if num_hap is not None and int(num_hap) != int(self.true_hap.shape[0]):
            raise ValueError(
                f"num_hap={num_hap} does not match true_hap rows={self.true_hap.shape[0]} "
                f"({self.combined_fa})"
            )
        self.num_hap = int(self.true_hap.shape[0]) if num_hap is None else int(num_hap)

    @classmethod
    def from_snv_matrix_path(
        cls,
        snv_matrix_path: str | Path,
        num_hap: int | None = None,
    ) -> "SWEREvaluator":
        combined_fa, snv_pos = infer_truth_paths_from_snv_matrix(snv_matrix_path)
        return cls(
            combined_fa=combined_fa,
            snv_pos=snv_pos,
            num_hap=num_hap,
        )

    def evaluate(self, rec_hap: np.ndarray) -> float:
        rec = np.asarray(rec_hap, dtype=np.int16)
        if rec.shape != self.true_hap.shape:
            raise ValueError(
                f"Shape mismatch between rec_hap {rec.shape} and true_hap {self.true_hap.shape}. "
                f"rec_hap must be (num_hap, num_snp)."
            )
        return swer_score(rec, self.true_hap)

    def evaluate_with_result(self, rec_hap: np.ndarray) -> SWERResult:
        rec = np.asarray(rec_hap, dtype=np.int16)
        score = self.evaluate(rec)
        return SWERResult(
            swer=score,
            rec_hap=rec,
            true_hap=self.true_hap,
            combined_fa=self.combined_fa,
            snv_pos=self.snv_pos,
        )


def read_hap(path: str | Path) -> np.ndarray:
    """Load a plain haplotype matrix from a text file (space-separated integers)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"hap file not found: {p}")
    arr = np.loadtxt(p, dtype=int)
    arr = np.asarray(arr, dtype=np.int16)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


def _load_rec_hap(path: str | Path) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"rec_hap file not found: {p}")
    if p.suffix.lower() == ".npy":
        arr = np.load(p)
    else:
        arr = np.loadtxt(p, dtype=int)
    arr = np.asarray(arr, dtype=np.int16)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


def _load_labels(path: str | Path) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"labels file not found: {p}")
    if p.suffix.lower() == ".npy":
        labels = np.load(p)
        return np.asarray(labels, dtype=np.int64).ravel()

    # Try plain numeric txt first.
    try:
        labels = np.loadtxt(p, dtype=int)
        return np.asarray(labels, dtype=np.int64).ravel()
    except Exception:
        pass

    # Support best_read_assignment.txt format:
    # filtered_read_idx original_read_idx hap_label
    parsed: list[int] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("filtered_read_idx"):
                continue
            toks = line.split()
            if len(toks) >= 3 and toks[0].isdigit():
                parsed.append(int(toks[2]))
    if not parsed:
        raise ValueError(f"Could not parse labels from: {p}")
    return np.asarray(parsed, dtype=np.int64)


def _rec_hap_from_labels(
    snv_matrix_path: str | Path,
    labels: np.ndarray,
    num_hap: int,
    min_read_covered_snps: int = 2,
) -> np.ndarray:
    snv_full = load_snv_matrix(snv_matrix_path)
    labels = np.asarray(labels, dtype=np.int64).ravel()

    if labels.shape[0] == snv_full.shape[0]:
        snv_used = snv_full
    else:
        keep = np.where(np.sum(snv_full != 0, axis=1) >= max(int(min_read_covered_snps), 1))[0]
        if labels.shape[0] != keep.shape[0]:
            raise ValueError(
                f"Label size {labels.shape[0]} does not match "
                f"SNV rows {snv_full.shape[0]} or filtered rows {keep.shape[0]}."
            )
        snv_used = snv_full[keep]

    return snv_to_haplotype_matrix(
        snv_matrix=snv_used,
        labels=labels,
        num_hap=num_hap,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute SWER/VER (XHap/DeepHapNet-compatible) for reconstructed haplotypes."
    )
    parser.add_argument("--snv-matrix", required=True, help="Path to *_SNV_matrix.txt")
    parser.add_argument("--rec-hap", help="Path to reconstructed haplotype matrix (.npy or txt)")
    parser.add_argument("--labels", help="Path to read labels (.npy, txt, or best_read_assignment.txt)")
    parser.add_argument("--num-hap", type=int, default=2, help="Number of haplotypes")
    parser.add_argument("--combined-fa", help="Path to combined.fa (optional; auto-inferred if omitted)")
    parser.add_argument("--snv-pos", help="Path to *_SNV_pos.txt (optional; auto-inferred if omitted)")
    parser.add_argument(
        "--min-read-covered-snps",
        type=int,
        default=2,
        help="Filtering threshold used when reconstructing rec_hap from labels",
    )
    args = parser.parse_args()

    if (args.rec_hap is None) == (args.labels is None):
        raise ValueError("Specify exactly one of --rec-hap or --labels.")

    if args.combined_fa and args.snv_pos:
        evaluator = SWEREvaluator(
            combined_fa=args.combined_fa,
            snv_pos=args.snv_pos,
            num_hap=args.num_hap,
        )
    else:
        evaluator = SWEREvaluator.from_snv_matrix_path(
            snv_matrix_path=args.snv_matrix,
            num_hap=args.num_hap,
        )

    if args.rec_hap:
        rec_hap = _load_rec_hap(args.rec_hap)
    else:
        labels = _load_labels(args.labels)
        rec_hap = _rec_hap_from_labels(
            snv_matrix_path=args.snv_matrix,
            labels=labels,
            num_hap=args.num_hap,
            min_read_covered_snps=args.min_read_covered_snps,
        )

    swer = evaluator.evaluate(rec_hap)
    print(f"combined.fa: {evaluator.combined_fa}")
    print(f"SNV_pos: {evaluator.snv_pos}")
    print(f"true_hap shape: {tuple(evaluator.true_hap.shape)}")
    print(f"rec_hap shape: {tuple(rec_hap.shape)}")
    print(f"SWER (exact): {swer:.10f}")


if __name__ == "__main__":
    main()
