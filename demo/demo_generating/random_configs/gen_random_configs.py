#!/usr/bin/env python3
"""
gen_random_configs.py
=====================
Genera configurazioni completamente casuali (gas ideale polidisperso) in un box cubico
con rho = 1: posizioni uniformi nel box, diametri da P(s) ~ s^-3 su [0.73, 1.63].

Diametri (--diameters):
  stratified (default): quantili equispaziati della CDF di P(s), poi mescolati. E' la stessa
      procedura di swapmc.cpp: ogni configurazione contiene lo stesso insieme di N diametri,
      assegnato in ordine casuale alle particelle.
  iid: N estrazioni indipendenti da P(s) per inversione della CDF (il multiinsieme dei
      diametri cambia da configurazione a configurazione).

Formati (--format):
  xyz: un file per configurazione, config_000000.xyz, ... con lo stesso formato di swapmc
       (riga 1: N; riga 2: header con L; poi righe "x y z sigma"). NON leggibile da ASE.
  extxyz: un file per configurazione, config_000000.extxyz, leggibile da ase.io.read:
       cella cubica, pbc, colonne species (specie fittizia "X"), pos e sigma (diametro).
       In ASE il diametro e' in atoms.arrays["sigma"].
  npz: un solo file configs.npz con positions (M,N,3), sigma (M,N), L.

Uso:
  python3 gen_random_configs.py --N 1000 --n-configs 5000 --out random_configs --seed 1
"""
import argparse
from pathlib import Path

import numpy as np

S_MIN, S_MAX, RHO = 0.73, 1.63, 1.0


def sample_diameters(N, rng, mode="stratified"):
    """Diametri da P(s) ~ s^-3 su [S_MIN, S_MAX] per inversione della CDF."""
    a, b = 1.0 / S_MIN**2, 1.0 / S_MAX**2
    if mode == "stratified":
        u = (np.arange(N) + 0.5) / N
    else:
        u = rng.random(N)
    s = 1.0 / np.sqrt(a - u * (a - b))
    if mode == "stratified":
        rng.shuffle(s)
    return s


def random_config(N, L, rng, mode):
    pos = rng.random((N, 3)) * L          # uniformi in [0, L)^3
    sig = sample_diameters(N, rng, mode)
    return pos, sig


def write_xyz(fname, pos, sig, L):
    with open(fname, "w") as f:
        f.write(f"{len(sig)}\n")
        f.write(f"L={L:.10g} columns: x y z sigma\n")
        np.savetxt(f, np.column_stack([pos, sig]), fmt="%.10f")


def write_extxyz(fname, pos, sig, L):
    """Extended xyz: cella, pbc e colonna 'sigma' come array per atomo (specie fittizia X)."""
    with open(fname, "w") as f:
        f.write(f"{len(sig)}\n")
        f.write(f'Lattice="{L:.10g} 0.0 0.0 0.0 {L:.10g} 0.0 0.0 0.0 {L:.10g}" '
                f'Properties=species:S:1:pos:R:3:sigma:R:1 pbc="T T T"\n')
        for (x, y, z), d in zip(pos, sig):
            f.write(f"X {x:.10f} {y:.10f} {z:.10f} {d:.10f}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--n-configs", type=int, required=True)
    ap.add_argument("--out", default="random_configs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--format", choices=["xyz", "extxyz", "npz"], default="xyz")
    ap.add_argument("--diameters", choices=["stratified", "iid"], default="stratified")
    args = ap.parse_args()

    L = (args.N / RHO) ** (1.0 / 3.0)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.format in ("xyz", "extxyz"):
        ext, writer = ("xyz", write_xyz) if args.format == "xyz" else ("extxyz", write_extxyz)
        for m in range(args.n_configs):
            pos, sig = random_config(args.N, L, rng, args.diameters)
            writer(out / f"config_{m:06d}.{ext}", pos, sig, L)
    else:
        P = np.empty((args.n_configs, args.N, 3))
        S = np.empty((args.n_configs, args.N))
        for m in range(args.n_configs):
            P[m], S[m] = random_config(args.N, L, rng, args.diameters)
        np.savez(out / "configs.npz", positions=P, sigma=S, L=L)

    print(f"{args.n_configs} configurazioni, N={args.N}, L={L:.6f}, diametri={args.diameters}, "
          f"formato={args.format} -> {out}")


if __name__ == "__main__":
    main()