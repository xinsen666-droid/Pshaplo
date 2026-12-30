# Runnable Example Dataset (`6_potato12_iter1`)

This directory provides a minimal, ready-to-run simulated hexaploid potato short-read test dataset ($K = 6$, 12× coverage, 10 kb locus; 240 reads × 384 heterozygous SNPs) with ground-truth haplotypes for verifying end-to-end execution of Pshaplo (`run_polyploid_rl.py`). This example directory is maintained in the GitHub repository alongside the frozen 26-file Zenodo v1.0.0 software archive (`https://doi.org/10.5281/zenodo.25749112`).

## Included Files
- `6_potato12_iter1_SNV_matrix.txt`: Read–SNP matrix (rows: reads; columns: heterozygous SNPs; `0` = uncovered, `1..4` = A/C/G/T).
- `6_potato12_iter1_SNV_pos.txt`: 1-based SNP coordinates corresponding to the columns of the matrix.
- `combined.fa`: Six simulated ground-truth haplotype sequences used for vector error rate (VER) evaluation.

## Run Command
From the repository root:

```bash
python run_polyploid_rl.py \
    --data-root examples \
    --haplotype-prefix 6_potato12_iter \
    --num-hap 6 \
    --num-iter 1 \
    --algo-runs 1 \
    --epochs 600 \
    --device cuda:0 \
    --node-order-mode degree \
    --set_seed \
    --seed 1029 \
    --output-dir outputs_example
```

To run on CPU instead of GPU, replace `--device cuda:0` with `--device cpu`.

## Output Files and Verified Reference Output
Running the command above writes reconstructed haplotypes (`*_hap0.txt` .. `*_hap5.txt`), read cluster labels (`*_labels.txt`), per-run metadata (`*_meta.json`), and an aggregated summary (`6_potato12_iter_results.txt`) under `outputs_example/`.

Under the reference environment used in the manuscript (**Python 3.11.13, PyTorch 2.3.0, CUDA 11.8, NVIDIA GeForce RTX 4090**) with `--set_seed --seed 1029` (default PPO + 3-round ILS, matching sheet `Data_Fig5` in `Supplementary_Tables_and_Source_Data.xlsx`):
- **Final PPO+ILS output (`seed 1029`)**: `MEC = 121`, `VER = 0.0235` (`0.023499`; runtime ~261 s; pre-ILS training `MEC = 129`, `VER = 0.0209`).
- Across deterministic seeds `1029`, `1030`, and `1031` on this single instance, final PPO+ILS MEC values are `121`, `123`, and `126` (`123.333 ± 2.517`, Supplementary Table S5).

> Note: Exact floating-point reproducibility depends on PyTorch/CUDA version and GPU/CPU backend, so minor numeric differences may occur on other hardware. This single-instance deterministic check is distinct from the unseeded five-dataset, five-run baseline mean reported in Main Text Table 4.
