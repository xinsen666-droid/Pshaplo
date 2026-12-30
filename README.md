# Pshaplo: consensus-aware reinforcement learning for haplotype assembly

## About
Pshaplo is an unsupervised sequential deep reinforcement-learning framework for diploid, polyploid, and viral quasispecies haplotype assembly directly from read–SNP matrices (`*_SNV_matrix.txt`), without requiring labeled training haplotypes or simulated pretraining.

Pshaplo constructs a weighted read-overlap graph with standardized structural features (plus allelic-dosage features for $K \ge 3$), fuses trainable per-read embeddings through a lightweight linear encoder with ploidy-matched candidate decoding (joint scoring for complementary diploids; permutation-equivariant shared scoring for arbitrary $K \ge 2$), optimizes clipped Proximal Policy Optimization (PPO) under consensus-increment, ambiguity-gated graph consistency, and dosage-guided predictive log-likelihood rewards (automatically setting the direct likelihood reward weight to `0.0` when $K > 10$ outside explicit reward-ablation runs), and applies strictly non-degrading Iterated Local Search (ILS) refinement.

## Dependencies
- Python >= 3.10 (all manuscript experiments used **Python 3.11.13**)
- PyTorch >= 2.0 (all manuscript experiments used **PyTorch 2.3.0** with **CUDA 11.8**)
- NumPy >= 1.24, < 2.0 (tested with **NumPy 1.26.4**)
- Matplotlib >= 3.7 (used when running `--ablation` curve plotting and `python -m common.ablation`)

> Note: Pshaplo takes preprocessed `*_SNV_matrix.txt` files directly as input. If generating read–SNP matrices from raw sequencing reads, standard alignment and variant preprocessing tools (e.g., BWA-MEM and SAMtools) follow XHap (and GAEseq/CAECseq utilities for viral quasispecies benchmarks).

## Installation
```bash
git clone https://github.com/xinsen666-droid/Pshaplo.git
cd Pshaplo

conda create -n pshaplo python=3.11 -y
conda activate pshaplo

# Install PyTorch matching your CUDA driver (example for CUDA 11.8 used in the paper):
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu118

# Install remaining Python dependencies:
pip install -r requirements.txt
```

## Directory Structure
```text
Pshaplo/
├── common/                     # SNV I/O, MEC/SWER/VER evaluation, PPO/ILS base loop, ablation utilities
├── polyploid_rl/               # Read-overlap graph, dosage features, actor-critic models, PPO trainers
├── run_diploid_rl.py           # Regional diploid (K=2) assembly in joint-input (flat) mode
├── run_polyploid_rl.py         # Regional assembly for K>=2 in permutation-equivariant shared-scoring mode
├── run_real_potato.py          # Real autotetraploid potato assembly (soltub20k_region1..10)
├── run_sparsehaplo_rl.py       # Chromosome-scale sparse assembly via overlapping windows & multi-GPU
├── examples/6_potato12_iter1/  # Minimal runnable hexaploid test dataset (hosted on GitHub; not in v1.0.0 ZIP)
├── requirements.txt
├── LICENSE
└── README.md
```

By default, the regional scripts (`run_diploid_rl.py`, `run_polyploid_rl.py`, and `run_real_potato.py`) look for datasets in a sibling `../data` or `../generate_data` directory adjacent to the `Pshaplo/` folder (or `./data` / `./generate_data` if placed inside the repository). You can also specify any custom path via `--data-root` or `--data-dir`.

- **Simulated datasets** (`run_diploid_rl.py`, `run_polyploid_rl.py`): `<data_root>/<haplotype_prefix><i>/<haplotype_prefix><i>_SNV_matrix.txt` (`i = 1 .. num_iter`), with optional sibling `combined.fa` and `<haplotype_prefix><i>_SNV_pos.txt` for automatic SWER/VER evaluation.
- **Real tetraploid potato** (`run_real_potato.py`): `<data_dir>/soltub20k_region<i>/soltub20k_region<i>_SNV_matrix.txt` (`i = 1 .. 10`).
- **Sparse chromosome-scale data** (`run_sparsehaplo_rl.py`): pass `--snv-matrix` and optional `--gt-file` directly.

## Input and Output
### Input
- **`*_SNV_matrix.txt`**: Read–SNP fragment matrix supported in both sparse `<snp_idx>,<allele>` text format (first line = total SNP count `S`, followed by one read per line; natively **0-indexed** `[0, S-1]` with automatic conversion of 1-indexed `[1, S]` inputs) and whitespace-separated dense `N × S` integer format (`0` = uncovered, `1` = A, `2` = C, `3` = G, `4` = T).
- **Ground-truth haplotypes (optional)**:
  - For regional simulated datasets (`run_diploid_rl.py`, `run_polyploid_rl.py`), `combined.fa` and `<prefix>_SNV_pos.txt` (1-indexed SNP positions) are discovered automatically in the same folder as `*_SNV_matrix.txt` to compute exact SWER ($K = 2$) or VER ($K \ge 3$).
  - For `run_sparsehaplo_rl.py`, pass `--gt-file` as either a plain whitespace-separated integer haplotype matrix (`K × S`) or a FASTA file (SNP-restricted of length `S`, or full-length reference paired with a sibling `<prefix>_SNV_pos.txt`).

### Output
- **Regional scripts (`run_diploid_rl.py`, `run_polyploid_rl.py`, `run_real_potato.py`)**:
  - `<output_dir>/<dataset>/run_XX/<name>_pretrain_hap<k>.txt` (`k = 0 .. K-1`): Reconstructed haplotype vector for haplotype `k` (`<name>` is `<dataset>_SNV_matrix` for `run_diploid_rl.py` / `run_polyploid_rl.py`, and `<region>` for `run_real_potato.py`).
  - `<output_dir>/<dataset>/run_XX/<name>_pretrain_labels.txt`: Read-to-haplotype cluster assignments.
  - `<output_dir>/<dataset>/run_XX/<name>_pretrain_meta.json`: Per-run summary metadata (`mec`, `phase`, `is_global_best`, and `swer` when ground truth is available).
  - `<output_dir>/<haplotype_prefix>_results.txt` (`run_diploid_rl.py`, `run_polyploid_rl.py`) or `<output_dir>/soltub20k_real_results.txt` (`run_real_potato.py`): Aggregated MEC and SWER/VER summary across runs and datasets.
  - `<output_dir>/ablation/<variant>/seed<seed>/<dataset>_runXX/mec_curve.{csv,png}`: Per-epoch MEC trajectory CSV and plot (written only when `--ablation` is set).
- **Chromosome-scale script (`run_sparsehaplo_rl.py`)**:
  - `<output_dir>/<stem>_haplo_rl_hap_matrix.npz`: Stitched whole-chromosome haplotype matrix (stored under key `hap`).
  - `<output_dir>/<stem>_haplo_rl_hap_matrix.txt`: Compact summary (`MEC`, `nblocks`, and optional `SWER`).
  - `<output_dir>/<stem>_results.txt`: Detailed per-chunk MEC log, final whole-chromosome metrics, and resource-usage summary.
  - `<output_dir>/<stem>_resource_usage.json`: End-to-end wall-clock runtime and peak CPU (RSS/PSS) / GPU VRAM statistics.
  - `<output_dir>/chunk_<pos>/`: Per-window saved haplotypes, read labels, and metadata.
  - Optional `--res-file`: Appends a tab-separated summary row (`output_dir`, `MEC`, `SWER`, `nblocks`) for multi-run aggregation.

## Usage
### 1. Diploid Regional Assembly — Joint-Input Mode (`run_diploid_rl.py`)
```bash
python run_diploid_rl.py \
    --haplotype-prefix 2_human_80x_iter \
    --num-iter 5 \
    --algo-runs 5 \
    --epochs 600 \
    --node-order-mode degree \
    --device cuda:0 \
    --output-dir outputs_diploid_rl
```

### 2. Polyploid & Viral Regional Assembly — Shared-Scoring Mode (`run_polyploid_rl.py`)
Supports all $K \ge 2$ (diploid short-read potato, polyploid potato/human, and viral quasispecies). Default training uses `--epochs 600` (`--epochs 1000` for 5-strain HIV); for $K > 10$, the direct likelihood reward is automatically disabled (`likelihood_reward_coef = 0.0`, except in explicit reward-ablation runs).
```bash
python run_polyploid_rl.py \
    --haplotype-prefix 4_potato30_iter \
    --num-hap 4 \
    --num-iter 5 \
    --algo-runs 5 \
    --epochs 600 \
    --node-order-mode degree \
    --device cuda:0 \
    --output-dir outputs_polyploid_rl
```

### 3. Real Autotetraploid Potato Assembly (`run_real_potato.py`)
```bash
python run_real_potato.py \
    --ploidy 4 \
    --algo-runs 5 \
    --epochs 600 \
    --node-order-mode degree \
    --device cuda:0 \
    --output-dir outputs_real_potato
```

### 4. Chromosome-Scale Sparse Assembly (`run_sparsehaplo_rl.py`)
Partitions large sparse matrices into 100-SNP windows with 10% overlap (`CHUNK_SIZE = 100`, `OVERLAP_FRAC = 0.1`), phases windows in parallel across `--num-gpus` (falling back to CPU if no GPU is visible), and stitches adjacent blocks by minimum Hamming distance:
```bash
python run_sparsehaplo_rl.py \
    --snv-matrix ../data/HG002/HG002_chr22_SNV_matrix.txt \
    --gt-file ../data/HG002/HG002_chr22_true_haplotypes.txt \
    --num-hap 2 \
    --epochs 600 \
    --output-dir test_output/run_1 \
    --num-gpus 3 \
    --min-read-covered-snps 1 \
    --min-overlap 1 \
    --use-flat-mode \
    --node-order-mode degree \
    --res-file HG002_chr22_results.txt
```

### 5. Controlled Ablation Experiments
All baseline comparisons run with `--set_seed` disabled by default (random initialization with TF32 enabled, retaining the lowest-MEC run out of `--algo-runs 5`, tie-broken by lowest SWER/VER). Deterministic seeding (`--set_seed --seed <int>`, e.g., `1029`, `1030`, `1031`) is used for controlled ablations:
```bash
python run_polyploid_rl.py \
    --haplotype-prefix 4_potato10_iter \
    --num-hap 4 \
    --num-iter 1 \
    --algo-runs 1 \
    --epochs 600 \
    --node-order-mode degree \
    --ablation no_likelihood_reward \
    --set_seed --seed 1029 \
    --device cuda:0 \
    --output-dir outputs_ablation

# Aggregate multi-seed ablation CSVs into comparison plots and summary tables
# (writes ablation_mec.png, ablation_mec_summary.csv, and ablation_mec_summary.txt):
python -m common.ablation outputs_ablation/ablation --out ablation_mec.png
```

### Key Arguments
| Option | Scripts | Description |
|--------|---------|-------------|
| `--haplotype-prefix` | `run_diploid_rl.py`, `run_polyploid_rl.py` | Dataset directory prefix (`<prefix>1 .. <prefix>N`) |
| `--num-hap` / `--ploidy` | `run_polyploid_rl.py`, `run_sparsehaplo_rl.py` / `run_real_potato.py` | Number of haplotypes / ploidy $K$ (default: `4`) |
| `--num-iter` | `run_diploid_rl.py`, `run_polyploid_rl.py` | Number of dataset instances per condition (default: `5`) |
| `--regions` | `run_real_potato.py` | Subset of region names to run (default: all 10 `soltub20k_region1..10`) |
| `--algo-runs` | Regional scripts | Independent runs per instance; lowest MEC retained (default: `5`; pass `1` for single-seed ablations) |
| `--epochs` | All | Maximum training epochs per instance or window (default: `600`) |
| `--node-order-mode` | All | Read ordering (`degree`, `confidence`, `hybrid`, `random`; default: `degree`) |
| `--device` | Regional scripts | Compute device, e.g., `cuda:0` or `cpu` (default: `cuda:0`) |
| `--output-dir` | All | Output directory (defaults: `outputs_diploid_rl`, `outputs_polyploid_rl`, `outputs_real_potato`, `outputs_sparse_haplo_rl`) |
| `--data-root` / `--data-dir` | Regional scripts | Dataset root directory (defaults to sibling `../data` or `../generate_data`, or `./data` / `./generate_data`) |
| `--snv-matrix`, `--gt-file` | `run_sparsehaplo_rl.py` | Input SNV matrix path and optional ground-truth haplotype file |
| `--num-gpus` | `run_sparsehaplo_rl.py` | Number of parallel GPUs for window phasing (default: all visible GPUs, or CPU if none) |
| `--min-read-covered-snps`, `--min-overlap` | `run_sparsehaplo_rl.py` | Minimum SNPs per read and minimum shared SNPs per overlap edge (default: `1`) |
| `--use-flat-mode` | `run_sparsehaplo_rl.py` | Optional boolean flag (default: `False`); use diploid joint-input (`K=2`) decoder instead of shared scorer |
| `--res-file` | `run_sparsehaplo_rl.py` | Append tab-separated run summary (`output_dir`, `MEC`, `SWER`, `nblocks`) to a shared file |
| `--set_seed`, `--seed` | All | Enable deterministic seeding and disable TF32 (default: OFF) |
| `--ablation` | Regional scripts | Run a single ablation variant with ILS off and save `mec_curve.{csv,png}` |
| `--no-likelihood-reward` | `run_real_potato.py` | Zero the likelihood reward weight only while keeping ILS ON (cannot be combined with `--ablation`) |

## Default Hyperparameters
All manuscript benchmarks use the following repository defaults (`polyploid_rl/config.py`, `common/rl_base.py`):
- **Adaptive discount factor ($\gamma$)**: scaled by read count $N$ as $\gamma = 0.99$ ($N \le 500$), $0.995$ ($500 < N \le 2000$), $0.998$ ($2000 < N \le 5000$), and $0.999$ ($N > 5000$).
- **Network & optimization**: `embed_dim = 32`, `hidden_dim = 256`, Xavier-uniform weight initialization (with zero linear biases), independent Adam optimizers (`lr = 4e-4`, `max_grad_norm = 1.0`, `value_coef = 0.5`), `ppo_epochs = 4`, `clip_ratio = 0.2`, `gae_lambda = 0.95`, linear policy temperature annealing $\tau: 2.2 \to 0.5$ (with a `1.5×` diploid boost whenever recent 20-epoch mean policy entropy falls below $15\% \log K$), and linear entropy weight annealing $\beta_{\mathrm{H}}: 0.06 \to 0.001$.
- **Rewards & ILS refinement**: diploid sign-aware graph consistency $\lambda_{\mathrm{G}} = 1.0$; polyploid reward weights $(\lambda_{\mathrm{G}}, \lambda_{\mathrm{C}}, \lambda_{\mathrm{L}}) = (1.0, 1.5, 0.2)$ with ambiguity temperature $T_a = 1.0$, Dirichlet smoothing strength $\alpha = 1$, and automatic $\lambda_{\mathrm{L}} = 0$ for $K > 10$ (outside explicit reward-ablation runs); strictly non-degrading 3-round Iterated Local Search (`local_passes = 2`, `cooldown = 3`, `kick_ratio = 0.08`).

## Benchmark Datasets
- **Public real potato sequencing data (*Solanum tuberosum* chromosome 5 capture-seq)**: Illumina HiSeq 2000 paired-end reads from NCBI SRA accession `SRR6173308` (sample `Progeny_33`, BioSample `SAMN07785219`, BioProject `PRJNA414303`), mapped to ten 20 kb intervals on chromosome 5 of assembly `SolTub_3.0` (`GCA_000226075.1`) and assembled at $K = 4$ following prior tetraploid potato benchmarks.
- **Public real human GIAB HG002 chromosome 22**: PacBio Sequel HiFi reads (4 SMRT Cells, GIAB Ashkenazim Trio) aligned to GRCh38 (`GCA_000001405.15`) and restricted to GIAB v4.2.1 high-confidence intervals (`53,244 × 26,252` read–SNP matrix).
- **Simulated potato short reads & human long reads**: diploid through hexaploid potato (`ART` MiSeq, $2 \times 250$ bp, from `SolTub_3.0` chromosome 5) and diploid through tetraploid human (`PBSIM2`, ~9 kb PacBio, from GRCh38) generated with `Haplogenerator` following the XHap benchmarking pipeline. A minimal runnable test dataset is included under `examples/6_potato12_iter1/`.
- **Archived SAVAGE viral quasispecies benchmarks**: 5-strain HIV, 10-strain HCV, and 15-strain ZIKV inputs (10 instances each, prepared following SAVAGE and NeurHap) used in this study are available from the corresponding author upon reasonable request.

## Citation
Sen Peng and Junwei Luo. *Pshaplo: consensus-aware reinforcement learning for haplotype assembly.* (Zenodo v1.0.0: https://doi.org/10.5281/zenodo.25749112)

## License
Released under the [MIT License](LICENSE). You may use, modify, and redistribute this code, including for commercial purposes, provided the copyright notice and permission notice are retained.
