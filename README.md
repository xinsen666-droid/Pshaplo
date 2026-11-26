# Pshaplo: Consensus-aware deep reinforcement learning for haplotype assembly

## About
Pshaplo is an unsupervised sequential deep reinforcement-learning framework for diploid, polyploid, and viral quasispecies haplotype assembly directly from read–SNP matrices (`SNV_matrix.txt`), without requiring labeled training haplotypes or simulated pretraining.

Pshaplo constructs a weighted read-overlap graph with standardized structural and allelic-dosage features, fuses trainable per-read embeddings through a lightweight linear encoder with ploidy-matched candidate decoding (joint scoring for complementary diploids; permutation-equivariant shared scoring for arbitrary $K \ge 2$), optimizes clipped Proximal Policy Optimization (PPO) under consensus-delta, local correlation, and dosage-posterior predictive log-likelihood rewards (automatically setting the direct likelihood reward weight to 0 when $K > 10$), and applies strictly non-degrading Iterated Local Search (ILS) refinement.

## Dependencies
- Python >= 3.10 (all manuscript experiments used **Python 3.11.13**)
- PyTorch >= 2.0 (all manuscript experiments used **PyTorch 2.3.0** with **CUDA 11.8**)
- NumPy >= 1.24, < 2.0 (tested with **NumPy 1.26.4**)
- Matplotlib >= 3.7 (used when running `--ablation` curve plotting and `common/ablation.py`)

> Note: Pshaplo takes preprocessed `SNV_matrix.txt` files directly as input. If generating read–SNP matrices from raw sequencing reads, standard alignment and variant preprocessing tools (e.g., BWA-MEM and SAMtools) follow XHap.

## Installation
```bash
git clone <REPOSITORY_URL>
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
├── requirements.txt
└── README.md
```

By default, the regional scripts (`run_diploid_rl.py`, `run_polyploid_rl.py`, and `run_real_potato.py`) look for datasets in a sibling `../data` or `../generate_data` directory adjacent to the `Pshaplo/` folder (or `./data` / `./generate_data` if placed inside the repository). You can also specify any custom path via `--data-root` or `--data-dir`.

- **Simulated datasets** (`run_diploid_rl.py`, `run_polyploid_rl.py`): `<data_root>/<haplotype_prefix><i>/<haplotype_prefix><i>_SNV_matrix.txt` (`i = 1 .. num_iter`).
- **Real tetraploid potato** (`run_real_potato.py`): `<data_dir>/soltub20k_region<i>/soltub20k_region<i>_SNV_matrix.txt` (`i = 1 .. 10`).
- **Sparse chromosome-scale data** (`run_sparsehaplo_rl.py`): pass `--snv-matrix` and optional `--gt-file` directly.

## Input and Output
### Input
- **`*_SNV_matrix.txt`**: Read–SNP fragment matrix supported in both sparse 1-indexed format (as in XHap / DeepHapNet) and whitespace-separated dense `N × S` integer format (`0` = uncovered, `1` = A, `2` = C, `3` = G, `4` = T).
- **Ground-truth haplotypes (optional)**: Discovered automatically for simulated datasets or passed via `--gt-file` in `run_sparsehaplo_rl.py` to compute SWER (diploid) or VER (polyploid).

### Output
- **Regional scripts (`run_diploid_rl.py`, `run_polyploid_rl.py`, `run_real_potato.py`)**:
  - `<output_dir>/<dataset>/run_XX/best_haplotypes.txt`: Reconstructed `K × S` haplotype matrix.
  - `<output_dir>/<dataset>/run_XX/best_read_to_hap.txt`: Read-to-haplotype cluster assignments.
  - `<output_dir>/<dataset>/run_XX/metrics.json`: Run summary metrics.
  - `<output_dir>/<prefix>_results.txt`: Aggregated MEC and SWER/VER summary across runs and datasets.
- **Chromosome-scale script (`run_sparsehaplo_rl.py`)**:
  - `<output_dir>/<stem>_haplo_rl_hap_matrix.npz` & `.txt`: Stitched whole-chromosome haplotype matrix (`hap`), total `MEC`, `nblocks`, and optional `SWER`.
  - `<output_dir>/<stem>_resource_usage.json`: Wall-clock runtime and peak CPU/GPU memory statistics.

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
Supports all $K \ge 2$ (diploid short-read potato, polyploid potato/human, and viral quasispecies). Default training uses `--epochs 600` (`--epochs 1000` for 5-strain HIV); for $K > 10$, the direct likelihood reward is automatically disabled (`likelihood_reward_coef = 0.0`).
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
Partitions large sparse matrices into 100-SNP windows with 10% overlap, phases windows in parallel across `--num-gpus`, and stitches adjacent blocks by minimum Hamming distance:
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

# Aggregate multi-seed ablation CSVs into comparison plots and summary tables:
python -m common.ablation outputs_ablation/ablation --out ablation_mec.png
```

### Key Arguments
| Option | Scripts | Description |
|--------|---------|-------------|
| `--haplotype-prefix` | `run_diploid_rl.py`, `run_polyploid_rl.py` | Dataset directory prefix (`<prefix>1 .. <prefix>N`) |
| `--num-hap` / `--ploidy` | `run_polyploid_rl.py`, `run_sparsehaplo_rl.py` / `run_real_potato.py` | Number of haplotypes / ploidy $K$ |
| `--num-iter` | `run_diploid_rl.py`, `run_polyploid_rl.py` | Number of dataset instances per condition (default: `5`) |
| `--algo-runs` | Regional scripts | Independent runs per instance; lowest MEC retained (default: `5`) |
| `--epochs` | All | Maximum training epochs per instance or window (default: `600`) |
| `--node-order-mode` | All | Read ordering (`degree`, `confidence`, `hybrid`, `random`; default: `degree`) |
| `--data-root` / `--data-dir` | Regional scripts | Dataset root directory (defaults to sibling `../data` or `../generate_data`) |
| `--snv-matrix`, `--gt-file` | `run_sparsehaplo_rl.py` | Input sparse SNV matrix path and optional ground-truth haplotype file |
| `--num-gpus` | `run_sparsehaplo_rl.py` | Number of parallel GPUs for window phasing (default: all visible GPUs) |
| `--use-flat-mode` | `run_sparsehaplo_rl.py` | Use diploid joint-input (`K=2`) decoder instead of shared scorer |
| `--set_seed`, `--seed` | All | Enable deterministic seeding (default: OFF) |
| `--ablation` | Regional scripts | Run a single ablation variant with ILS off and save `mec_curve.csv` |

## Citation
Sen Peng, Junwei Luo, and Fei Guo. *Consensus-aware deep reinforcement learning for haplotype assembly with Pshaplo.*

## License
Released under the [MIT License](LICENSE). You may use, modify, and redistribute this code, including for commercial purposes, provided the copyright notice and permission notice are retained.
