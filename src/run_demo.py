"""Toy illustration on synthetic data: what a randomized Hadamard rotation does
to the covariance of anisotropic, correlated vectors.

Inspired by Vecchiato et al., Venice: Universal Spectral Rate-Distortion
Quantization Framework for Vector Search (arXiv:2612.43859).

Every setting below is the toy's own choice, not the paper's:
  * dimension d = 128, eigenvalues lambda_k proportional to k^(-alpha), alpha in [0, 2]
  * two kinds of eigenbasis: "generic" (uniformly random orthogonal) and
    "aligned" (a small random perturbation of the coordinate axes)
  * rotation M = H diag(s), H the normalized Sylvester Hadamard matrix, s random signs

For a covariance C (before and after rotation) the toy measures:
  * off-diagonal energy fraction  sum_{i != j} C_ij^2 / sum_ij C_ij^2
  * diagonal CV, the std / mean of the per-coordinate variances

Exact facts the toy checks numerically:
  * a rotation keeps tr(C) and sum_ij C_ij^2 fixed
  * so the off-diagonal fraction is at most 1 - r_eff / d, where
    r_eff = tr(C)^2 / sum(lambda^2), with equality only for a flat diagonal
  * for a uniformly random rotation, E[CV^2] = 2 (d / r_eff - 1) / (d + 2)

Run from the repo root:  python3 src/run_demo.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = 128                          # dimension (power of two for Hadamard)
ALPHAS = np.linspace(0.0, 2.0, 9)  # spectral decay exponents swept
SEEDS = [0, 1, 2]                # random bases and signs per setting
KINDS = ["generic", "aligned"]   # eigenbasis types
EPS_ALIGNED = 0.15               # size of the perturbation for the aligned basis
ALPHA_REF = 1.0                  # decay used for the headline numbers
N_SAMPLES = 20000                # vectors drawn for the sampled check
OUT_DIR = "results"


def hadamard(d):
    """Normalized Sylvester Hadamard matrix of size d (d a power of two)."""
    h = np.array([[1.0]])
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(d)


def spectrum(alpha, d=D):
    """Eigenvalues proportional to k^(-alpha), scaled so the trace equals d."""
    lam = np.arange(1, d + 1, dtype=float) ** (-alpha)
    return lam / lam.mean()


def effective_rank(lam):
    """Participation ratio tr^2 / sum(lambda^2). Equals d for an isotropic spectrum."""
    return float(lam.sum() ** 2 / np.sum(lam ** 2))


def eigenbasis(kind, rng, d=D):
    """Orthogonal matrix whose columns are the eigenvectors of the toy covariance.

    generic: QR of a Gaussian matrix with sign fix, which is uniformly random.
    aligned: QR of identity plus a small Gaussian matrix, so eigenvectors stay
    close to the coordinate axes and raw variances follow the spectrum.
    """
    g = rng.standard_normal((d, d))
    a = g if kind == "generic" else np.eye(d) + EPS_ALIGNED * g / np.sqrt(d)
    q, r = np.linalg.qr(a)
    return q * np.sign(np.diag(r))


def cov_stats(c):
    """Return (off-diagonal energy fraction, diagonal CV) of a covariance matrix."""
    diag = np.diag(c)
    total = float(np.sum(c * c))
    off_frac = 1.0 - float(np.sum(diag * diag)) / total
    cv = float(diag.std() / diag.mean())
    return off_frac, cv


def haar_cv(reff, d=D):
    """sqrt of E[CV^2] of the diagonal after a uniformly random rotation."""
    return float(np.sqrt(max(0.0, 2.0 * (d / reff - 1.0) / (d + 2.0))))


def sweep(h):
    """Sweep alpha for both basis kinds. Returns per-alpha averages and checks."""
    rows = {k: {"raw_off": [], "rht_off": [], "raw_cv": [], "rht_cv": []} for k in KINDS}
    reffs, violations, max_frob = [], 0, 0.0
    for alpha in ALPHAS:
        lam = spectrum(alpha)
        reff = effective_rank(lam)
        reffs.append(reff)
        bound = 1.0 - reff / D
        for ki, kind in enumerate(KINDS):
            acc = {name: [] for name in rows[kind]}
            for seed in SEEDS:
                rng = np.random.default_rng([seed, ki])  # same basis for every alpha
                q = eigenbasis(kind, rng)
                s = rng.choice([-1.0, 1.0], size=D)
                c = (q * lam) @ q.T
                m = h * s  # equals H @ diag(s)
                c_rot = m @ c @ m.T
                frob_change = abs(np.sum(c_rot ** 2) / np.sum(c ** 2) - 1.0)
                max_frob = max(max_frob, float(frob_change))
                for tag, mat in (("raw", c), ("rht", c_rot)):
                    off, cv = cov_stats(mat)
                    acc[tag + "_off"].append(off)
                    acc[tag + "_cv"].append(cv)
                    if off > bound + 1e-9:
                        violations += 1
            for name in acc:
                rows[kind][name].append(float(np.mean(acc[name])))
    return rows, np.array(reffs), violations, max_frob


def sampled_check(h):
    """Rotate drawn vectors (aligned basis, alpha = ALPHA_REF) and compare the
    sample covariance with the exact rotated covariance."""
    rng = np.random.default_rng(12345)
    lam = spectrum(ALPHA_REF)
    q = eigenbasis("aligned", rng)
    s = rng.choice([-1.0, 1.0], size=D)
    z = rng.standard_normal((N_SAMPLES, D))
    x = (z * np.sqrt(lam)) @ q.T          # rows are x = Q diag(sqrt(lam)) z
    y = (x * s) @ h.T                     # rows are y = H diag(s) x
    c_hat = y.T @ y / N_SAMPLES
    m = h * s
    c_exact = m @ ((q * lam) @ q.T) @ m.T
    return cov_stats(c_hat)[0], cov_stats(c_exact)[0]


def make_figure(rows, reffs, path):
    """Two panels: off-diagonal energy fraction and diagonal CV against r_eff."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.6), dpi=120)
    bound = 1.0 - reffs / D
    g, a = rows["generic"], rows["aligned"]

    ax1.plot(reffs, bound, color="0.75", lw=4, label="flat-diagonal limit 1 - r_eff/d")
    ax1.plot(reffs, g["raw_off"], "o--", color="0.45", mfc="white", label="generic basis, raw")
    ax1.plot(reffs, g["rht_off"], "o-", color="0.45", label="generic basis, rotated")
    ax1.plot(reffs, a["raw_off"], "s--", color="black", mfc="white", label="aligned basis, raw")
    ax1.plot(reffs, a["rht_off"], "s-", color="black", label="aligned basis, rotated")
    ax1.set_xscale("log")
    ax1.set_xlabel("effective rank r_eff (log scale)")
    ax1.set_ylabel("off-diagonal share of covariance energy")
    ax1.set_title("Energy off the diagonal", fontsize=9)
    ax1.legend(fontsize=6.5, loc="upper right")

    ax2.plot(reffs, [haar_cv(r) for r in reffs], ":", color="black", lw=2,
             label="random-rotation formula")
    ax2.plot(reffs, g["raw_cv"], "o--", color="0.45", mfc="white", label="generic basis, raw")
    ax2.plot(reffs, g["rht_cv"], "o-", color="0.45", label="generic basis, rotated")
    ax2.plot(reffs, a["rht_cv"], "s-", color="black", label="aligned basis, rotated")
    ax2.set_xscale("log")
    ax2.set_xlabel("effective rank r_eff (log scale)")
    ax2.set_ylabel("diagonal CV (std / mean of variances)")
    ax2.set_title("Leftover unevenness of the diagonal", fontsize=9)
    ax2.legend(fontsize=6.5, loc="upper right")

    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7)
        ax.grid(True, color="0.9")
    fig.suptitle("Synthetic data: randomized Hadamard rotation of anisotropic "
                 "covariances (toy, d=%d)" % D, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    """Run the sweep, print a summary, write results.json and figure.png."""
    os.makedirs(OUT_DIR, exist_ok=True)
    h = hadamard(D)
    rows, reffs, violations, max_frob = sweep(h)
    off_sampled, off_exact = sampled_check(h)

    print("Toy illustration on synthetic data (d=%d, %d seeds)" % (D, len(SEEDS)))
    print("alpha  r_eff  limit | off raw/rot aligned  off rot generic | "
          "cv rot aligned  cv rot generic  cv formula")
    for i, alpha in enumerate(ALPHAS):
        a, g = rows["aligned"], rows["generic"]
        print("%5.2f %6.1f %6.3f | %8.3f %8.3f %12.3f    | %10.3f %14.3f %11.3f" % (
            alpha, reffs[i], 1 - reffs[i] / D, a["raw_off"][i], a["rht_off"][i],
            g["rht_off"][i], a["rht_cv"][i], g["rht_cv"][i], haar_cv(reffs[i])))
    print("limit violations (should be 0): %d" % violations)
    print("max relative change in Frobenius energy under rotation: %.2e" % max_frob)
    print("sampled check at alpha=%.1f, aligned basis: off share %.4f (sample) vs %.4f (exact)"
          % (ALPHA_REF, off_sampled, off_exact))

    i = int(np.argmin(np.abs(ALPHAS - ALPHA_REF)))
    r4 = lambda v: round(float(v), 4)  # noqa: E731
    results = {
        "setup": "d=%d, alpha=%.1f" % (D, ALPHA_REF),
        "reff_ref": r4(reffs[i]),
        "limit_ref": r4(1 - reffs[i] / D),
        "off_raw_aligned": r4(rows["aligned"]["raw_off"][i]),
        "off_rot_aligned": r4(rows["aligned"]["rht_off"][i]),
        "off_rot_generic": r4(rows["generic"]["rht_off"][i]),
        "off_rot_sampled": r4(off_sampled),
        "cv_raw_aligned": r4(rows["aligned"]["raw_cv"][i]),
        "cv_rot_aligned": r4(rows["aligned"]["rht_cv"][i]),
        "cv_rot_generic": r4(rows["generic"]["rht_cv"][i]),
        "cv_formula": r4(haar_cv(reffs[i])),
        "limit_violations": int(violations),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    make_figure(rows, reffs, os.path.join(OUT_DIR, "figure.png"))
    print("wrote %s and %s" % (os.path.join(OUT_DIR, "results.json"),
                               os.path.join(OUT_DIR, "figure.png")))


if __name__ == "__main__":
    main()
