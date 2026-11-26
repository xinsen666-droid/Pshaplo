"""Shared modules used by both diploid (diploid) and polyploid (polyploid_rl) pipelines.

Exposes:
- Runtime constants: ALLOW_TF32, DETERMINISTIC, DEFAULT_SEED
- SNV I/O: load_snv_matrix, chunk_data
- Graph helpers: _filter_informative_reads
- MEC: MEC, MECEvaluator, MECResult, best_match, snv_to_haplotype_matrix
- SWER: SWER, SWEREvaluator, SWERResult, read_hap, read_true_hap, infer_truth_paths_from_snv_matrix
- Generic utils: set_seed, configure_runtime, discover_snv_matrix_file, resolve_experiment_groups,
                 format_float_list, format_hap_counts, save_matrix_txt, save_best_assignment_txt,
                 save_experiment_results_txt, select_best_mec_swer_index, validate_args, get_device
"""
from .runtime import ALLOW_TF32, DETERMINISTIC, DEFAULT_SEED
from .io import load_snv_matrix, chunk_data
from .graph_utils import _filter_informative_reads
from .mec import (
    MEC,
    MECEvaluator,
    MECResult,
    best_match,
    snv_to_haplotype_matrix,
)
from .swer import (
    SWER,
    SWEREvaluator,
    SWERResult,
    read_hap,
    read_true_hap,
    infer_truth_paths_from_snv_matrix,
)
from .utils import (
    NODE_ORDER_MODES,
    set_seed,
    configure_runtime,
    discover_snv_matrix_file,
    resolve_experiment_groups,
    format_float_list,
    format_hap_counts,
    save_matrix_txt,
    save_best_assignment_txt,
    save_experiment_results_txt,
    select_best_mec_swer_index,
    validate_args,
    get_device,
    str2bool,
    apply_seed_and_runtime,
)

__all__ = [
    "ALLOW_TF32",
    "DETERMINISTIC",
    "DEFAULT_SEED",
    "NODE_ORDER_MODES",
    "load_snv_matrix",
    "chunk_data",
    "_filter_informative_reads",
    "MEC",
    "MECEvaluator",
    "MECResult",
    "best_match",
    "snv_to_haplotype_matrix",
    "SWER",
    "SWEREvaluator",
    "SWERResult",
    "read_hap",
    "read_true_hap",
    "infer_truth_paths_from_snv_matrix",
    "set_seed",
    "configure_runtime",
    "discover_snv_matrix_file",
    "resolve_experiment_groups",
    "format_float_list",
    "format_hap_counts",
    "save_matrix_txt",
    "save_best_assignment_txt",
    "save_experiment_results_txt",
    "select_best_mec_swer_index",
    "validate_args",
    "get_device",
    "str2bool",
    "apply_seed_and_runtime",
]
