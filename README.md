# Random Rotations and Leftover Cross Talk in Anisotropic Embeddings

On synthetic anisotropic covariances, a randomized Hadamard rotation flattens per-coordinate variance only by moving energy into cross-correlations, and the toy measures how close that gets to an exact limit of 1 - r_eff/d.

Inspired by Vecchiato et al., Venice: Universal Spectral Rate-Distortion Quantization Framework for Vector Search (arXiv:2612.43859). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/hadamard-rotation-crosstalk-toy-3859/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Toy setup (dimension and spectrum exponent) | d=128, alpha=1.0 |
| Effective rank r_eff (dimensions) | 18.0308 |
| Limit on off-diagonal share, 1 - r_eff/d (fraction) | 0.8591 |
| Off-diagonal share, aligned basis, before rotation | 0.0364 |
| Off-diagonal share, aligned basis, after rotation | 0.8586 |
| Off-diagonal share, generic basis, after rotation | 0.8481 |
| Off-diagonal share, aligned, rotated, from samples | 0.8604 |
| Diagonal unevenness (std/mean), aligned, before | 2.4167 |
| Diagonal unevenness (std/mean), aligned, after | 0.0636 |
| Diagonal unevenness (std/mean), generic, after | 0.2789 |
| Closed-form random-rotation unevenness (std/mean) | 0.3063 |
| Cases above the limit (count) | 0 |

- Across all 9 spectra and 3 seeds, the rotation never pushed the off-diagonal share above the limit 1 - r_eff/d (0 limit violations), and the Frobenius energy changed by at most 7.77e-16 in relative terms.
- With the aligned basis, the rotation raised the off-diagonal share from small to near the limit. At alpha 1.00 it went from 0.036 to 0.859 (limit 0.859), and at alpha 2.00 from 0.042 to 0.980 (limit 0.981).
- For the aligned basis at alpha 1.0, the rotation made the diagonal close to flat. Its unevenness (std / mean) fell from 2.4167 to 0.0636.
- With the generic basis, the leftover diagonal unevenness after rotation grew as the effective rank fell, from 0.033 at r_eff 118.2 to 0.813 at r_eff 2.5. It stayed close to, but a little below, the closed-form random-rotation value (0.036 and 0.883).
- A sampled check with 20000 drawn vectors at alpha 1.0 (aligned basis) gave an off-diagonal share of 0.8604, against 0.8584 from the exact covariance.

## Limits

- This is a toy illustration on synthetic covariances the code generates (d=128, power-law spectra, 3 seeds). It uses none of the paper's data or models.
- It is not a test of the paper's method, and it does not reproduce or check any published number.
- In the generic case, the measured diagonal unevenness sits below the closed-form value in every row with alpha above 0, and the gap widens as the effective rank falls. So the formula is a close guide here, not an exact match.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
