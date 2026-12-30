# Runnable Example Dataset (`6_potato12_iter1`)

This directory provides a minimal, ready-to-run simulated hexaploid potato short-read test dataset ($K = 6$, 12x coverage, 10 kb locus; 240 reads x 384 heterozygous SNPs) with ground-truth haplotypes for end-to-end verification of Pshaplo (`run_polyploid_rl.py`).

## Included Files
- `6_potato12_iter1_SNV_matrix.txt`: Read-SNP matrix (rows: reads; columns: heterozygous SNPs; `0` = uncovered, `1..4` = A/C/G/T).
- `6_potato12_iter1_SNV_pos.txt`: SNP coordinates corresponding to the columns of the matrix.
- `combined.fa`: Six simulated ground-truth haplotype sequences used for vector error rate (VER) evaluation.

## Run Command (Deterministic Verification)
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

## Expected Reference Results (Supplementary Table S5 / `Data_Fig5`)
Evaluated on PyTorch 2.3.0 / CUDA 11.8 (RTX 4090) with `--set_seed` across seeds 1029, 1030, and 1031:
- **Seed 1029**: PPO-only MEC = `129` (VER = `0.0209`); PPO+ILS MEC = `121` (VER = `0.0235`).
- **Seed 1030**: PPO-only MEC = `130` (VER = `0.0331`); PPO+ILS MEC = `123` (VER = `0.0383`).
- **Seed 1031**: PPO-only MEC = `133` (VER = `0.0157`); PPO+ILS MEC = `126` (VER = `0.0183`).
- **Three-seed mean +/- SD**: PPO-only MEC = `130.667 +/- 2.082`; PPO+ILS MEC = `123.333 +/- 2.517`.
