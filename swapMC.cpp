// swapmc.cpp
// Swap Monte Carlo per un vetro polidisperso 3D, rho = 1, P(s) ~ s^-3, s in [0.73, 1.63]
// Potenziale: Ninarello, Berthier, Coslovich, PRX 7, 021039 (2017)
// Compilazione: g++ -O3 -march=native -std=c++17 swapmc.cpp -o swapmc
// Uso: ./swapmc N T n_sweep_equil n_sweep_prod seed [prefix] [snapshot_every_sweeps] [file_di_partenza.xyz]

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace std;

// ============================================================================
// PARAMETRI DEL MODELLO
// ============================================================================
constexpr double S_MIN   = 0.73;
constexpr double S_MAX   = 1.63;
constexpr double RHO     = 1.0;
constexpr double P_SWAP  = 0.2;   // probabilita' di proporre uno swap
constexpr double D_SWAP  = 0.2;   // finestra massima |s_i - s_j| per proporre lo swap
constexpr double TARGET_ACC = 0.30; // accettanza target per le mosse di spostamento

// ============================================================================
// POTENZIALE (Ninarello, Berthier, Coslovich, PRX 7, 021039)
// v(r) = EPS_ENERGY [ (sigma_ij/r)^12 + c0 + c2 (r/sigma_ij)^2 + c4 (r/sigma_ij)^4 ]  per r < X_CUT sigma_ij
// con v, v', v'' = 0 in r = X_CUT sigma_ij;  sigma_ij = (si+sj)/2 (1 - EPS_NONADD |si-sj|)
// ============================================================================
constexpr double EPS_ENERGY = 1.0;   // unita' di energia
constexpr double EPS_NONADD = 0.2;   // parametro di non additivita'
constexpr double X_CUT      = 1.25;  // cutoff in unita' di sigma_ij
constexpr double X_CUT2     = X_CUT * X_CUT;

const double C0 = -28.0 * pow(X_CUT, -12);
const double C2 =  48.0 * pow(X_CUT, -14);
const double C4 = -21.0 * pow(X_CUT, -16);

inline double sigma_ij(double si, double sj) {
    return 0.5 * (si + sj) * (1.0 - EPS_NONADD * fabs(si - sj));
}

// Cutoff della coppia (usato solo per dimensionare le celle)
inline double pair_cutoff(double si, double sj) {
    return X_CUT * sigma_ij(si, sj);
}

// Energia di coppia, r2 = r_ij^2. Il controllo del cutoff e' interno: restituisce 0 per r >= X_CUT sigma_ij.
inline double pair_energy(double r2, double si, double sj) {
    const double sg = sigma_ij(si, sj);
    const double x2 = r2 / (sg * sg);
    if (x2 >= X_CUT2) return 0.0;
    const double x4  = x2 * x2;
    const double x6  = x4 * x2;
    const double x12 = x6 * x6;
    return EPS_ENERGY * (1.0 / x12 + C0 + C2 * x2 + C4 * x4);
}
// ============================================================================

struct Sim {
    int N;
    double L, T, beta;
    vector<array<double,3>> x;
    vector<double> s;

    // cell list
    int nc;            // celle per lato
    double cl;         // lato cella
    double rc2max;     // (cutoff massimo)^2, per scartare subito le coppie lontane
    vector<int> head, nxt, prv, cellOf;

    mt19937_64 rng;
    uniform_real_distribution<double> U01{0.0, 1.0};

    double delta;      // ampiezza massima spostamento

    // ---------- utilita' ----------
    inline double rnd() { return U01(rng); }

    inline int cellIndex(const array<double,3>& p) const {
        int cx = min(nc - 1, (int)(p[0] / cl));
        int cy = min(nc - 1, (int)(p[1] / cl));
        int cz = min(nc - 1, (int)(p[2] / cl));
        return (cx * nc + cy) * nc + cz;
    }

    inline double wrap(double v) const {
        v -= L * floor(v / L);
        if (v >= L) v = 0.0;
        return v;
    }

    inline double mimg(double d) const { return d - L * nearbyint(d / L); }

    void cellInsert(int i) {
        int c = cellIndex(x[i]);
        cellOf[i] = c;
        prv[i] = -1;
        nxt[i] = head[c];
        if (head[c] != -1) prv[head[c]] = i;
        head[c] = i;
    }

    void cellRemove(int i) {
        int c = cellOf[i];
        if (prv[i] != -1) nxt[prv[i]] = nxt[i];
        else head[c] = nxt[i];
        if (nxt[i] != -1) prv[nxt[i]] = prv[i];
    }

    // ---------- inizializzazione ----------
    void init(int N_, double T_, unsigned long long seed) {
        N = N_; T = T_; beta = 1.0 / T;
        rng.seed(seed);
        L = cbrt((double)N / RHO);

        // diametri: campionamento stratificato da P(s) ~ s^-3 (inversione della CDF)
        const double a = 1.0 / (S_MIN * S_MIN), b = 1.0 / (S_MAX * S_MAX);
        s.resize(N);
        for (int k = 0; k < N; ++k) {
            double u = (k + 0.5) / N;
            s[k] = 1.0 / sqrt(a - u * (a - b));
        }
        shuffle(s.begin(), s.end(), rng);

        // posizioni: reticolo cubico semplice (primi N siti)
        int n = (int)ceil(cbrt((double)N));
        double a0 = L / n;
        x.resize(N);
        int k = 0;
        for (int ix = 0; ix < n && k < N; ++ix)
            for (int iy = 0; iy < n && k < N; ++iy)
                for (int iz = 0; iz < n && k < N; ++iz, ++k)
                    x[k] = {(ix + 0.5) * a0, (iy + 0.5) * a0, (iz + 0.5) * a0};

        // cutoff massimo (scansione su griglia di diametri)
        double rcmax = 0.0;
        const int G = 40;
        for (int p = 0; p <= G; ++p)
            for (int q = 0; q <= G; ++q) {
                double si = S_MIN + (S_MAX - S_MIN) * p / G;
                double sj = S_MIN + (S_MAX - S_MIN) * q / G;
                rcmax = max(rcmax, pair_cutoff(si, sj));
            }
        rc2max = rcmax * rcmax;
        nc = (int)floor(L / rcmax);
        if (nc < 3) {
            cerr << "ERRORE: N troppo piccolo (L/rcut_max < 3). Aumenta N.\n";
            exit(1);
        }
        cl = L / nc;
        head.assign(nc * nc * nc, -1);
        nxt.assign(N, -1); prv.assign(N, -1); cellOf.assign(N, 0);
        for (int i = 0; i < N; ++i) cellInsert(i);

        delta = 0.1;
    }

    // Legge un .xyz scritto da writeSnapshot e sostituisce x, s, delta.
    // Da chiamare DOPO init(N, T, seed), con lo stesso N.
    void readSnapshot(const string& fname) {
        ifstream f(fname);
        if (!f) { cerr << "ERRORE: impossibile aprire " << fname << "\n"; exit(1); }
        int Nf; f >> Nf;
        if (Nf != N) { cerr << "ERRORE: N nel file (" << Nf << ") diverso da " << N << "\n"; exit(1); }
        string hdr; getline(f, hdr); getline(f, hdr);
        double Lf = -1, df = -1;
        size_t p = hdr.find("L=");     if (p != string::npos) Lf = atof(hdr.c_str() + p + 2);
        p = hdr.find("delta=");        if (p != string::npos) df = atof(hdr.c_str() + p + 6);
        if (Lf > 0 && fabs(Lf - L) > 1e-4 * L) { cerr << "ERRORE: L incompatibile\n"; exit(1); }
        for (int i = 0; i < N; ++i) f >> x[i][0] >> x[i][1] >> x[i][2] >> s[i];
        if (!f) { cerr << "ERRORE: file di partenza incompleto\n"; exit(1); }
        if (df > 0) delta = df;
        fill(head.begin(), head.end(), -1);
        for (int i = 0; i < N; ++i) cellInsert(i);
    }

    // ---------- energie ----------
    // Energia della particella i (con diametro s[i]) alla posizione p, escludendo se' stessa.
    double energyAt(int i, const array<double,3>& p) const {
        int cx = min(nc - 1, (int)(p[0] / cl));
        int cy = min(nc - 1, (int)(p[1] / cl));
        int cz = min(nc - 1, (int)(p[2] / cl));
        const double si = s[i];
        double E = 0.0;
        for (int dx = -1; dx <= 1; ++dx) {
            int ax = (cx + dx + nc) % nc;
            for (int dy = -1; dy <= 1; ++dy) {
                int ay = (cy + dy + nc) % nc;
                for (int dz = -1; dz <= 1; ++dz) {
                    int az = (cz + dz + nc) % nc;
                    int c = (ax * nc + ay) * nc + az;
                    for (int k = head[c]; k != -1; k = nxt[k]) {
                        if (k == i) continue;
                        double rx = mimg(p[0] - x[k][0]);
                        double ry = mimg(p[1] - x[k][1]);
                        double rz = mimg(p[2] - x[k][2]);
                        double r2 = rx*rx + ry*ry + rz*rz;
                        if (r2 >= rc2max) continue;          // scarto rapido: oltre il cutoff massimo
                        E += pair_energy(r2, si, s[k]);      // il cutoff esatto e' dentro pair_energy
                    }
                }
            }
        }
        return E;
    }

    inline double pairEnergy(int i, int j) const {
        double rx = mimg(x[i][0] - x[j][0]);
        double ry = mimg(x[i][1] - x[j][1]);
        double rz = mimg(x[i][2] - x[j][2]);
        double r2 = rx*rx + ry*ry + rz*rz;
        return pair_energy(r2, s[i], s[j]);
    }

    double totalEnergy() const {
        double E = 0.0;
        for (int i = 0; i < N; ++i) E += energyAt(i, x[i]);
        return 0.5 * E;
    }

    // ---------- mosse ----------
    bool tryDisplace(double& dE_out) {
        int i = (int)(rnd() * N);
        array<double,3> xn;
        for (int a = 0; a < 3; ++a)
            xn[a] = wrap(x[i][a] + delta * (2.0 * rnd() - 1.0));

        double Eold = energyAt(i, x[i]);
        double Enew = energyAt(i, xn);
        double dE = Enew - Eold;
        if (dE <= 0.0 || rnd() < exp(-beta * dE)) {
            int cnew = cellIndex(xn);
            if (cnew != cellOf[i]) {
                cellRemove(i);
                x[i] = xn;
                cellInsert(i);
            } else {
                x[i] = xn;
            }
            dE_out = dE;
            return true;
        }
        dE_out = 0.0;
        return false;
    }

    // Ritorna: 0 = non proposta (|ds| > D_SWAP), 1 = rifiutata, 2 = accettata
    int trySwap(double& dE_out) {
        dE_out = 0.0;
        int i = (int)(rnd() * N);
        int j = (int)(rnd() * N);
        if (i == j) return 0;
        if (fabs(s[i] - s[j]) > D_SWAP) return 0;

        // E_locale = E_i + E_j - v_ij (la coppia ij e' contata due volte in E_i + E_j)
        double Eold = energyAt(i, x[i]) + energyAt(j, x[j]) - pairEnergy(i, j);
        swap(s[i], s[j]);
        double Enew = energyAt(i, x[i]) + energyAt(j, x[j]) - pairEnergy(i, j);
        double dE = Enew - Eold;
        if (dE <= 0.0 || rnd() < exp(-beta * dE)) {
            dE_out = dE;
            return 2;
        }
        swap(s[i], s[j]); // rifiuto: ripristina
        return 1;
    }

    // ---------- I/O ----------
    void writeSnapshot(const string& fname) const {
        ofstream f(fname);
        f << N << "\n" << "L=" << L << " T=" << T << " delta=" << delta << " columns: x y z sigma\n";
        f.precision(10);
        for (int i = 0; i < N; ++i)
            f << x[i][0] << " " << x[i][1] << " " << x[i][2] << " " << s[i] << "\n";
    }
};

int main(int argc, char** argv) {
    if (argc < 6) {
        cerr << "Uso: " << argv[0]
             << " N T n_sweep_equil n_sweep_prod seed [prefix] [snapshot_every_sweeps] [file_di_partenza.xyz]\n";
        return 1;
    }
    int N = atoi(argv[1]);
    double T = atof(argv[2]);
    long nEq = atol(argv[3]);
    long nProd = atol(argv[4]);
    unsigned long long seed = strtoull(argv[5], nullptr, 10);
    string prefix = (argc > 6) ? argv[6] : "run";
    long snapEvery = (argc > 7) ? atol(argv[7]) : 0;

    Sim sim;
    sim.init(N, T, seed);
    if (argc > 8) sim.readSnapshot(argv[8]);
    double E = sim.totalEnergy();
    printf("# N=%d L=%.6f T=%.4f p_swap=%.2f d_swap=%.2f cells/lato=%d\n",
           N, sim.L, T, P_SWAP, D_SWAP, sim.nc);
    printf("# E/N iniziale = %.8f\n", E / N);

    ofstream flog(prefix + "_log.dat");
    flog << "# sweep  E/N  acc_disp  acc_swap  delta\n";
    flog.precision(10);

    long totalSweeps = nEq + nProd;
    long dispTry = 0, dispAcc = 0, swapProp = 0, swapAcc = 0;

    for (long sw = 1; sw <= totalSweeps; ++sw) {
        for (int step = 0; step < N; ++step) {
            double dE;
            if (sim.rnd() < P_SWAP) {
                int r = sim.trySwap(dE);
                if (r >= 1) ++swapProp;
                if (r == 2) { ++swapAcc; E += dE; }
            } else {
                ++dispTry;
                if (sim.tryDisplace(dE)) { ++dispAcc; E += dE; }
            }
        }

        // adattamento del passo solo in equilibrazione (ogni 100 sweep)
        if (sw <= nEq && sw % 100 == 0 && dispTry > 0) {
            double acc = (double)dispAcc / dispTry;
            sim.delta *= (acc > TARGET_ACC) ? 1.05 : 0.95;
            sim.delta = min(sim.delta, 0.5 * sim.L);
            dispTry = dispAcc = 0;
        }

        if (sw % 100 == 0) {
            double accD = dispTry ? (double)dispAcc / dispTry : 0.0;
            double accS = swapProp ? (double)swapAcc / swapProp : 0.0;
            flog << sw << " " << E / N << " " << accD << " " << accS << " " << sim.delta << "\n";
            if (sw > nEq) { dispTry = dispAcc = swapProp = swapAcc = 0; }
        }

        // snapshot di produzione, incluso quello al tempo 0 (sw == nEq)
        if (snapEvery > 0 && sw >= nEq && (sw - nEq) % snapEvery == 0)
            sim.writeSnapshot(prefix + "_conf_" + to_string(sw) + ".xyz");

        if (sw == nEq) {
            printf("# fine equilibrazione: delta=%.5f E/N=%.8f\n", sim.delta, E / N);
            dispTry = dispAcc = swapProp = swapAcc = 0;
        }
    }

    double Echeck = sim.totalEnergy();
    printf("# E/N finale (tracciata) = %.8f | ricalcolata = %.8f\n", E / N, Echeck / N);
    sim.writeSnapshot(prefix + "_final.xyz");
    return 0;
}