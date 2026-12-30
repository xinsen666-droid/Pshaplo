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

## Output Files
Running the command above writes reconstructed haplotypes (`*_hap0.txt` .. `*_hap5.txt`), read cluster labels (`*_labels.txt`), per-run metadata (`*_meta.json`), and an aggregated MEC/VER summary (`6_potato12_iter_results.txt`) under `outputs_example/`.
