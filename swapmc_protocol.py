#!/usr/bin/env python3
"""
swapmc_protocol.py
==================
Driver Python per il programma C++ `swapmc` (Swap MC, vetro polidisperso 3D, rho = 1).

Cosa fa
-------
1. Ciclo sulle temperature (in ordine DECRESCENTE). Per ogni T e per ogni replica
   lancia `swapmc` partendo dalla configurazione finale del gradino precedente
   (stessa replica). Il primo T parte dal reticolo.
2. Per ogni run calcola la self-intermediate scattering function F_s(k,t) dagli
   snapshot di produzione (tempo = sweep MC) e ne ricava tau_alpha (F_s = 1/e).
   Le particelle sono identificate per diametro (--track diameter): uno swap accettato
   conta come scambio di posizioni, quindi tau_alpha misura il rilassamento con swap.
3. Verifica l'equilibrio:
     - tau_alpha raggiunto e produzione >= n_tau * tau_alpha
     - tau_alpha risolto dagli snapshot (tau >= 5 * passo tra snapshot)
     - E/N senza drift (test sulla pendenza dei blocchi)
     - invarianza per traslazione temporale (tau dalla 1a meta' ~ tau dalla 2a meta')
     - accordo di E/N tra repliche
   Se un controllo fallisce il run viene RIPETUTO, ripartendo dalla configurazione
   finale e con durate ricalcolate dal tau_alpha misurato (max_attempts tentativi).
4. Il tau_alpha misurato guida la durata dei gradini successivi.

Prerequisiti
------------
- `swapmc` compilato con le modifiche (lettura snapshot, snapshot a t=0, delta nell'header).
- numpy.

Uso (esempio)
-------------
python3 swapmc_protocol.py --exe ./swapmc --N 1000 \
        --temps 0.20 0.15 0.12 0.10 0.09 0.08 --reps 4 --jobs 4

Unita': il tempo e' misurato in sweep MC (1 sweep = N mosse tentate, swap inclusi).
"""
import argparse
import math
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


# ============================================================================
# I/O
# ============================================================================
def read_xyz(fname):
    """Legge un file scritto da Sim::writeSnapshot. Ritorna (pos[N,3], sigma[N])."""
    d = np.loadtxt(fname, skiprows=2)
    return d[:, :3], d[:, 3]


def sweep_of(path):
    return int(re.search(r"_conf_(\d+)\.xyz$", path.name).group(1))


def load_trajectory(prefix, N, track="diameter"):
    """
    Carica gli snapshot `<prefix>_conf_<sweep>.xyz`. Ritorna (sweeps[Ns], u[Ns,N,3], fold).

    track="diameter": la particella e' identificata dal suo diametro (unico, conservato dallo swap).
        Uno swap accettato equivale a uno scambio di posizioni tra due particelle: e' la
        convenzione che misura il rilassamento della dinamica con swap. Le posizioni restano
        ripiegate nel box (fold=True: la minima immagine si applica allo spostamento t0 -> t0+lag).
    track="index": la particella e' identificata dall'indice (solo spostamenti locali; lo swap
        non muove la particella). Posizioni non ripiegate con unwrap cumulativo (fold=False).
    """
    prefix = Path(prefix)
    files = sorted(prefix.parent.glob(prefix.name + "_conf_*.xyz"), key=sweep_of)
    if len(files) < 8:
        raise RuntimeError(f"Troppi pochi snapshot ({len(files)}) per {prefix}")
    sweeps = np.array([sweep_of(f) for f in files])
    if np.unique(np.diff(sweeps)).size != 1:
        raise RuntimeError("Snapshot non equispaziati")
    L = N ** (1.0 / 3.0)  # rho = 1
    data = [np.loadtxt(f, skiprows=2) for f in files]
    pos = np.array([d[:, :3] for d in data])   # (Ns, N, 3)
    sig = np.array([d[:, 3] for d in data])    # (Ns, N)
    if track == "diameter":
        order = np.argsort(sig, axis=1)
        pos = np.take_along_axis(pos, order[:, :, None], axis=1)
        return sweeps, pos, True
    d = np.diff(pos, axis=0)
    d -= L * np.round(d / L)
    if np.abs(d).max() > 0.4 * L:
        print(f"  [WARN] spostamento tra snapshot > 0.4 L in {prefix}: unwrap inaffidabile")
    u = np.concatenate([pos[:1], pos[:1] + np.cumsum(d, axis=0)])
    return sweeps, u, False


# ============================================================================
# Fattore di struttura -> scelta di k
# ============================================================================
def structure_factor_peak(pos, kmin=3.0, kmax=12.0, dk=0.25):
    """Posizione del primo picco di S(k) (media su vettori d'onda compatibili con il box)."""
    N = len(pos)
    L = N ** (1.0 / 3.0)
    nmax = int(kmax * L / (2 * np.pi))
    ns = np.arange(-nmax, nmax + 1)
    n = np.array(np.meshgrid(ns, ns, ns, indexing="ij")).reshape(3, -1).T
    kk = 2 * np.pi * np.linalg.norm(n, axis=1) / L
    m = (kk >= kmin) & (kk <= kmax)
    n, kk = n[m], kk[m]
    S = np.empty(len(n))
    for a in range(0, len(n), 4000):
        q = 2 * np.pi * n[a:a + 4000] / L
        ph = pos @ q.T
        S[a:a + 4000] = (np.cos(ph).sum(0) ** 2 + np.sin(ph).sum(0) ** 2) / N
    edges = np.arange(kmin, kmax + dk, dk)
    which = np.digitize(kk, edges)
    best_k, best_S = None, -1.0
    for b in np.unique(which):
        sel = which == b
        if sel.sum() < 6:
            continue
        if S[sel].mean() > best_S:
            best_S, best_k = S[sel].mean(), kk[sel].mean()
    return best_k, best_S


# ============================================================================
# Self-intermediate scattering function
# ============================================================================
def fib_dirs(K):
    """K direzioni quasi uniformi sulla sfera (spirale di Fibonacci)."""
    i = np.arange(K) + 0.5
    phi = np.arccos(1 - 2 * i / K)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def make_lags(maxlag, n):
    return np.unique(np.round(np.logspace(0, np.log10(max(maxlag, 1)), n)).astype(int))


def self_isf(u, lags, k, i0, i1, L=None, nk=24, max_origins=150):
    """
    F_s(k, lag) = < (1/N) sum_i exp(i k . [r_i(t0+lag) - r_i(t0)]) >, mediata su origini
    t0 negli indici snapshot [i0, i1) e su nk direzioni di k (|k| = k).
    Se L e' dato, lo spostamento viene ridotto alla minima immagine (posizioni ripiegate).
    """
    kv = k * fib_dirs(nk).T  # (3, nk)
    F = np.full(len(lags), np.nan)
    for a, lag in enumerate(lags):
        last = i1 - 1 - lag
        if last < i0:
            continue
        nor = min(max_origins, last - i0 + 1)
        origins = np.unique(np.linspace(i0, last, nor).astype(int))
        acc = 0.0
        for o in origins:
            dr = u[o + lag] - u[o]
            if L is not None:
                dr = dr - L * np.round(dr / L)
            acc += np.cos(dr @ kv).mean()
        F[a] = acc / len(origins)
    return F


def tau_alpha(t, F):
    """Primo istante in cui F_s < 1/e (interpolazione lineare in log t). inf se non raggiunto."""
    ok = ~np.isnan(F)
    t, F = t[ok], F[ok]
    idx = np.where(F < 1 / np.e)[0]
    if len(idx) == 0:
        return np.inf
    j = idx[0]
    if j == 0:
        return float(t[0])
    f = (1 / np.e - F[j - 1]) / (F[j] - F[j - 1])
    return float(np.exp(np.log(t[j - 1]) + f * (np.log(t[j]) - np.log(t[j - 1]))))


# ============================================================================
# Controllo dell'energia dal log di swapmc
# ============================================================================
def energy_check(logfile, n_eq, nblocks=10):
    """Media di E/N in produzione, errore a blocchi e z-score della pendenza (drift)."""
    d = np.atleast_2d(np.loadtxt(logfile))
    e = d[d[:, 0] > n_eq, 1]
    if len(e) < 2 * nblocks:
        return np.nan, np.nan, np.inf
    m = np.array([b.mean() for b in np.array_split(e, nblocks)])
    x = np.arange(nblocks)
    slope, icpt = np.polyfit(x, m, 1)
    res = m - (slope * x + icpt)
    se = math.sqrt((res ** 2).sum() / (nblocks - 2) / ((x - x.mean()) ** 2).sum())
    z = abs(slope) / se if se > 0 else 0.0
    return float(m.mean()), float(m.std(ddof=1) / math.sqrt(nblocks)), float(z)


# ============================================================================
# Pianificazione e lancio dei run
# ============================================================================
def ceil100(x):
    return int(math.ceil(x / 100.0) * 100)


def plan(cfg, tau):
    """Durate (in sweep) a partire da una stima di tau_alpha."""
    n_eq = max(2000, ceil100(cfg.n_eq_tau * tau))
    n_prod = max(4000, ceil100(cfg.n_tau * tau))  # >= 40 punti di log per il test di E/N
    snap = max(1, int(tau / cfg.snaps_per_tau))
    return n_eq, n_prod, snap


def run_cpp(cfg, T, n_eq, n_prod, seed, prefix, snap, infile):
    cmd = [cfg.exe, str(cfg.N), f"{T:.6f}", str(n_eq), str(n_prod), str(seed), str(prefix), str(snap)]
    if infile is not None:
        cmd.append(str(infile))
    with open(f"{prefix}_stdout.txt", "w") as fo:
        subprocess.run(cmd, check=True, stdout=fo)


def analyse(cfg, T, prefix, n_eq, n_prod, snap, k):
    sweeps, u, fold = load_trajectory(prefix, cfg.N, cfg.track)
    Lbox = cfg.N ** (1.0 / 3.0) if fold else None
    Ns, dt = len(sweeps), int(sweeps[1] - sweeps[0])

    # F_s su tutta la produzione
    lags = make_lags(Ns // 2, 40)
    t = lags * dt
    F = self_isf(u, lags, k, 0, Ns, Lbox)
    tau = tau_alpha(t, F)
    np.savetxt(f"{prefix}_Fs.dat", np.column_stack([t, F]), header=f"k={k:.4f} T={T:.5f}\n t_sweep  Fs")

    # invarianza per traslazione temporale: prima meta' vs seconda meta'
    h = Ns // 2
    lh = make_lags(max(h // 2, 1), 30)
    th = lh * dt
    tau1 = tau_alpha(th, self_isf(u, lh, k, 0, h, Lbox))
    tau2 = tau_alpha(th, self_isf(u, lh, k, h, Ns, Lbox))

    E, Esem, z = energy_check(f"{prefix}_log.dat", n_eq)

    flags = []
    if not np.isfinite(tau):
        flags.append("tau_alpha non raggiunto nella finestra")
    else:
        if n_prod < cfg.n_tau_min * tau:
            flags.append(f"produzione corta: {n_prod / tau:.1f} tau_alpha")
        if tau < 5 * snap:
            flags.append("tau_alpha non risolto (snapshot troppo radi)")
    if z > 3:
        flags.append(f"drift in E/N (z={z:.1f})")
    if np.isfinite(tau1) and np.isfinite(tau2):
        if max(tau1, tau2) / min(tau1, tau2) > cfg.tti_ratio:
            flags.append(f"TTI violata (tau 1a meta'={tau1:.3g}, 2a meta'={tau2:.3g})")
    elif np.isfinite(tau):
        flags.append("TTI non verificabile (tau non raggiunto in una meta')")

    if not cfg.keep_snapshots:
        for f in Path(prefix).parent.glob(Path(prefix).name + "_conf_*.xyz"):
            f.unlink()
    return dict(tau=tau, tau1=tau1, tau2=tau2, E=E, Esem=Esem, z=z, flags=flags, ok=not flags)


def run_replica(cfg, T, iT, rep, start_file, tau_est, k):
    """Esegue (e se serve ripete) il run di una replica a temperatura T."""
    d = Path(cfg.out) / f"T{T:.4f}" / f"rep{rep}"
    d.mkdir(parents=True, exist_ok=True)
    infile = start_file
    res = None
    for att in range(cfg.max_attempts):
        n_eq, n_prod, snap = plan(cfg, tau_est)
        prefix = d / f"att{att}"
        seed = cfg.seed + 100003 * rep + 1009 * att + 7919 * iT
        run_cpp(cfg, T, n_eq, n_prod, seed, prefix, snap, infile)
        res = analyse(cfg, T, prefix, n_eq, n_prod, snap, k)
        res.update(n_eq=n_eq, n_prod=n_prod, snap=snap, attempts=att + 1)
        infile = Path(f"{prefix}_final.xyz")  # si riparte da qui se si ripete
        if res["ok"]:
            break
        tau = res["tau"]
        if not np.isfinite(tau):
            tau_est = max(2 * tau_est, float(n_prod))      # tau oltre la finestra
        else:
            tau_est = max(tau, 1.0) * (1.0 if res["tau"] < 5 * snap or n_prod < cfg.n_tau_min * tau else 2.0)
    final = d / "final.xyz"
    shutil.copy(infile, final)  # infile = _final.xyz dell'ultimo tentativo
    res.update(T=T, rep=rep, final=str(final))
    return res


# ============================================================================
# Main
# ============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default="./swapmc")
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--temps", type=float, nargs="+", required=True, help="temperature, in ordine decrescente")
    ap.add_argument("--reps", type=int, default=2, help="repliche indipendenti per ogni T")
    ap.add_argument("--jobs", type=int, default=2, help="processi in parallelo (repliche)")
    ap.add_argument("--out", default="swap_runs")
    ap.add_argument("--k", type=float, default=None, help="modulo di k per F_s (default: picco di S(k) a T0)")
    ap.add_argument("--tau0", type=float, default=20.0, help="stima iniziale di tau_alpha a T0 (sweep)")
    ap.add_argument("--tau-growth", type=float, default=3.0, help="crescita attesa di tau_alpha tra due T")
    ap.add_argument("--n-tau", type=float, default=30.0, help="durata produzione in unita' di tau_alpha")
    ap.add_argument("--n-tau-min", type=float, default=20.0, help="minimo accettato per il controllo")
    ap.add_argument("--n-eq-tau", type=float, default=20.0, help="durata equilibrazione in unita' di tau_alpha")
    ap.add_argument("--snaps-per-tau", type=float, default=20.0)
    ap.add_argument("--tti-ratio", type=float, default=1.5, help="rapporto massimo tra tau delle due meta'")
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--track", choices=["diameter", "index"], default="diameter",
                    help="identita' delle particelle in F_s: per diametro (default, include l'effetto "
                         "dello swap) o per indice (solo spostamenti locali)")
    ap.add_argument("--keep-snapshots", action="store_true")
    ap.add_argument("--stop-on-fail", action="store_true")
    cfg = ap.parse_args()

    temps = list(cfg.temps)
    if temps != sorted(temps, reverse=True):
        ap.error("--temps deve essere in ordine decrescente")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- scelta di k dal primo picco di S(k) a T0 ---
    k = cfg.k
    if k is None:
        pre = out / "pre_k"
        run_cpp(cfg, temps[0], 2000, 0, cfg.seed, pre, 0, None)
        pos, _ = read_xyz(f"{pre}_final.xyz")
        k, Sk = structure_factor_peak(pos)
        print(f"# k da S(k) a T={temps[0]}: k={k:.3f} (S={Sk:.2f}). Controlla che sia il primo picco; "
              f"altrimenti usa --k.")
    print(f"# k = {k:.3f}")

    summary = out / "summary.dat"
    with open(summary, "w") as f:
        f.write("# T  tau_alpha(media geom.)  std_ln_tau  E/N  sem_E  repliche_ok/tot\n")

    starts = [None] * cfg.reps
    tau_est = cfg.tau0
    for iT, T in enumerate(temps):
        with ProcessPoolExecutor(max_workers=cfg.jobs) as ex:
            futs = [ex.submit(run_replica, cfg, T, iT, r, starts[r], tau_est, k) for r in range(cfg.reps)]
            results = [fu.result() for fu in futs]

        taus = np.array([r["tau"] for r in results])
        fin = taus[np.isfinite(taus)]
        tau_g = float(np.exp(np.log(fin).mean())) if len(fin) else np.inf
        std_ln = float(np.log(fin).std(ddof=1)) if len(fin) > 1 else np.nan
        Es = np.array([r["E"] for r in results])
        sems = np.array([r["Esem"] for r in results])
        n_ok = sum(r["ok"] for r in results)

        # accordo di E/N tra repliche
        rep_flags = []
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                err = math.hypot(sems[i], sems[j])
                if np.isfinite(err) and abs(Es[i] - Es[j]) > 3 * err:
                    rep_flags.append(f"E/N repliche {i}-{j} discordanti")

        print(f"T={T:.4f}  tau_alpha={tau_g:.4g}  E/N={np.nanmean(Es):.6f}  repliche ok {n_ok}/{cfg.reps}")
        for r in results:
            for fl in r["flags"]:
                print(f"   [rep{r['rep']}] {fl}")
        for fl in rep_flags:
            print(f"   {fl}")
        with open(summary, "a") as f:
            f.write(f"{T:.5f} {tau_g:.6g} {std_ln:.4g} {np.nanmean(Es):.8f} {np.nanmean(sems):.3g} "
                    f"{n_ok}/{cfg.reps}\n")

        if (n_ok < cfg.reps or rep_flags) and cfg.stop_on_fail:
            print("# Stop: equilibrio non verificato.")
            break

        starts = [Path(r["final"]) for r in results]
        tau_est = cfg.tau_growth * (tau_g if np.isfinite(tau_g) else tau_est * cfg.tau_growth)


if __name__ == "__main__":
    main()