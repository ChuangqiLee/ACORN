"""Synthetic check of the model-(G) proposition of the paper's appendix (Gaussian model of two visits).

Synthetic data only: no project file is read. In the printed output, 'naive' is the as-acquired change (beta = 1) and
'meet' the common-subset change (beta = 0); 'W(beta*)' is ACORN with the optimal weight.
Run:  python -I -B model_g_check.py > model_g_check_output.txt

Model (G). Two visits t = 1, 2. (Y_1, Y_2) bivariate Gaussian, common mean nu, common variance v > 0, correlation r.
At visit t, K sources S^t = Y_t 1 + Z^t with Z^t ~ N(0, Sigma), Z^1, Z^2 and (Y_1, Y_2) mutually independent.
Per-visit Bayes readings m_c^(t) = E[Y_t | S_c^t] for a proper subset c and for the top configuration (all K sources).

Three routes are compared for every setting and both directions (A = 1, A = 2):
  closed : the closed forms of the proposition;
  exact  : exact second moments by Gaussian linear algebra (every quantity is linear in the latent vector);
  mc     : Monte Carlo with n pairs (sample moments, and the realised excess computed from the change estimators).
"""
import numpy as np

N_PAIRS = 2_000_000


def bayes_coef(v, Sigma, idx):
    """Coefficients a (length K, zero outside idx) of m - nu = a^T (S - nu 1) and the MSE of the Bayes reading on idx."""
    K = Sigma.shape[0]
    one = np.ones(len(idx))
    C = v * np.outer(one, one) + Sigma[np.ix_(idx, idx)]
    w = np.linalg.solve(C, v * one)
    a = np.zeros(K)
    a[idx] = w
    mse = v - v * one @ w
    return a, mse


def closed_forms(v, r, Sigma, c):
    K = Sigma.shape[0]
    _, mse_top = bayes_coef(v, Sigma, list(range(K)))
    _, mse_c = bayes_coef(v, Sigma, list(c))
    M = mse_c - mse_top
    kap = mse_top / v
    out = dict(mse_top=mse_top, mse_c=mse_c, M_AA=M, M_BB=M, M_AB=r * M * M / v,
               beta_star=1 - r * M / v, beta_circ=1 - r * mse_c / v,
               C_A=-r * kap * M, C_B=r * kap * M, A5d=r * kap * (v - mse_c),
               slope_F=1 - kap, kappa_top=kap,
               ratio_naive=1 - 2 * r * kap)
    out["ratio_meet"] = 1 - 2 * r * kap / out["beta_star"]
    out["ratio_W_star"] = out["ratio_meet"]
    out["meet_condition"] = r * (mse_c + mse_top) <= v
    return out


def Pi(beta, M_AA, M_AB, M_BB):
    g = 1 - beta
    return g * g * M_AA - 2 * g * M_AB + M_BB


def exact_moments(v, r, Sigma, c, A):
    """Exact moments by linear algebra on the latent vector W = (Y1 - nu, Y2 - nu, Z^1, Z^2)."""
    K = Sigma.shape[0]
    a_top, _ = bayes_coef(v, Sigma, list(range(K)))
    a_c, _ = bayes_coef(v, Sigma, list(c))
    D = 2 + 2 * K
    Cov = np.zeros((D, D))
    Cov[0, 0] = Cov[1, 1] = v
    Cov[0, 1] = Cov[1, 0] = r * v
    Cov[2:2 + K, 2:2 + K] = Sigma
    Cov[2 + K:, 2 + K:] = Sigma

    def Yt(t):
        l = np.zeros(D); l[t - 1] = 1.0; return l

    def S(t, a):  # a^T (S^t - nu 1) = (a^T 1) (Y_t - nu) + a^T Z^t
        l = np.zeros(D); l[t - 1] = a.sum()
        off = 2 if t == 1 else 2 + K
        l[off:off + K] = a
        return l

    def m_top(t): return S(t, a_top)      # m - nu
    def m_c(t): return S(t, a_c)
    def R(t): return m_top(t) - m_c(t)
    def e(t): return Yt(t) - m_top(t)
    E = lambda l1, l2: float(l1 @ Cov @ l2)   # all quantities have mean 0 except m (mean nu), handled below
    B = 3 - A
    res = dict(M_AA=E(R(A), R(A)), M_BB=E(R(B), R(B)), M_AB=E(R(A), R(B)),
               C_A=E(e(A) - e(B), R(A)), C_B=E(e(A) - e(B), R(B)),
               A5d=E(e(A) - e(B), m_c(B)),   # E[(e_A - e_B) m_c^B]; the nu part vanishes as E[e_t] = 0
               mse_top=E(e(A), e(A)), mse_c=E(Yt(A) - m_c(A), Yt(A) - m_c(A)))
    F = m_top(2) - m_top(1)
    Dl = Yt(2) - Yt(1)
    res["slope_F"] = E(F, Dl) / E(Dl, Dl) if r < 1 else float("nan")
    res["beta_star"] = 1 - res["M_AB"] / res["M_AA"]
    res["beta_circ"] = res["beta_star"] + res["C_A"] / res["M_AA"]
    sB = 1 if B == 2 else -1

    def X(beta):  # MSE(T_W(beta)) - MSE(F), T - Delta = s_B[(e_A - e_B) - (R_B - (1-beta) R_A)]
        g = 1 - beta
        lT = sB * ((e(A) - e(B)) - (R(B) - g * R(A)))
        lF = sB * (e(A) - e(B))
        return E(lT, lT) - E(lF, lF)
    res["X"] = X
    return res


def monte_carlo(v, nu, r, Sigma, c, n, rng):
    K = Sigma.shape[0]
    a_top, _ = bayes_coef(v, Sigma, list(range(K)))
    a_c, _ = bayes_coef(v, Sigma, list(c))
    L = np.linalg.cholesky(np.array([[v, r * v], [r * v, v]]) + 1e-15 * np.eye(2))
    Y = nu + rng.standard_normal((n, 2)) @ L.T
    Lz = np.linalg.cholesky(Sigma)
    data = {}
    for t in (1, 2):
        Z = rng.standard_normal((n, K)) @ Lz.T
        St = Y[:, t - 1:t] + Z
        data[t] = dict(Y=Y[:, t - 1], mt=nu + (St - nu) @ a_top, mc=nu + (St - nu) @ a_c)
    return data


def mc_moments(data, A, betas):
    B = 3 - A
    sB = 1 if B == 2 else -1
    d = {t: dict(R=data[t]["mt"] - data[t]["mc"], e=data[t]["Y"] - data[t]["mt"]) for t in (1, 2)}
    RA, RB, eA, eB = d[A]["R"], d[B]["R"], d[A]["e"], d[B]["e"]
    de = eA - eB
    n = len(RA)

    def mean_se(x):
        return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n))
    out = dict(M_AA=mean_se(RA * RA), M_BB=mean_se(RB * RB), M_AB=mean_se(RA * RB),
               C_A=mean_se(de * RA), C_B=mean_se(de * RB), A5d=mean_se(de * data[B]["mc"]))
    F = data[2]["mt"] - data[1]["mt"]
    Dl = data[2]["Y"] - data[1]["Y"]
    out["slope_F"] = float(np.cov(F, Dl)[0, 1] / Dl.var(ddof=1)) if Dl.var() > 0 else float("nan")
    mseF = np.mean((F - Dl) ** 2)
    X, P = {}, {}
    for b in betas:
        imp = (1 - b) * RA
        T = sB * (data[B]["mc"] + imp - data[A]["mt"])
        X[b] = float(np.mean((T - Dl) ** 2) - mseF)
        P[b] = float(np.mean((RB - imp) ** 2))
    out["X"], out["Pi"] = X, P
    return out


SETTINGS = [
    # name, v, nu, r, Sigma, c
    ("S1 K=2 indep sd(0.5,0.7) r=0.95 c={1}", 1.0, 0.0, 0.95, np.diag([0.5 ** 2, 0.7 ** 2]), (0,)),
    ("S2 K=2 indep sd(0.3,1.0) r=0.50 c={2}", 1.0, 2.0, 0.50, np.diag([0.3 ** 2, 1.0 ** 2]), (1,)),
    ("S3 K=4 indep sd(.6,.4,.8,1) r=0.80 c={1,3}", 2.5, 0.0, 0.80, np.diag([0.6, 0.4, 0.8, 1.0]) ** 2, (0, 2)),
    ("S4 K=3 corr noise r=0.90 c={2} nu=3", 1.0, 3.0, 0.90,
     np.array([[0.36, 0.3 * 0.6 * 0.5, 0.3 * 0.6 * 0.9], [0.3 * 0.6 * 0.5, 0.25, 0.3 * 0.5 * 0.9],
               [0.3 * 0.6 * 0.9, 0.3 * 0.5 * 0.9, 0.81]]), (1,)),
    ("S5 K=2 r=0 (A5 holds) c={1}", 1.0, 0.0, 0.00, np.diag([0.25, 0.25]), (0,)),
    ("S6 K=2 poor readings sd(1.5,1.2) r=0.95 c={1}", 1.0, 0.0, 0.95, np.diag([1.5 ** 2, 1.2 ** 2]), (0,)),
    ("S7 K=4 r=0.99 c={4} nu=-1", 1.5, -1.0, 0.99, np.diag([0.5, 0.7, 0.9, 0.6]) ** 2, (3,)),
    ("S8 K=3 high noise r=0.30 c={1,2}", 1.0, 0.0, 0.30, np.diag([1.8, 1.4, 1.1]) ** 2, (0, 1)),
]


def main():
    rng = np.random.default_rng(20261114)
    print("Model (G) check; numpy", np.__version__, "; pairs per setting", N_PAIRS)
    n_fail = 0
    n_checks = 0
    for (name, v, nu, r, Sigma, c) in SETTINGS:
        cf = closed_forms(v, r, Sigma, c)
        data = monte_carlo(v, nu, r, Sigma, c, N_PAIRS, rng)
        print("\n=== " + name)
        print("  v=%.3f r=%.3f MSE(top)=%.5f MSE(c)=%.5f kappa_top=%.5f M=%.5f  r(MSE(c)+MSE(top))/v=%.4f  meet condition %s"
              % (v, r, cf["mse_top"], cf["mse_c"], cf["kappa_top"], cf["M_AA"], r * (cf["mse_c"] + cf["mse_top"]) / v,
                 cf["meet_condition"]))
        for A in (1, 2):
            ex = exact_moments(v, r, Sigma, c, A)
            bs = cf["beta_star"]
            betas = [0.0, 0.25, 0.5, 0.75, 1.0, bs, cf["beta_circ"]]
            mc = mc_moments(data, A, betas)
            print("  direction A=%d (full visit %s)" % (A, "first" if A == 1 else "second"))
            print("    %-10s %12s %12s %12s %10s %s" % ("quantity", "closed", "exact", "mc", "mc_se", "verdict"))
            for q in ("M_AA", "M_BB", "M_AB", "C_A", "C_B", "A5d"):
                m, se = mc[q]
                ok_ex = abs(cf[q] - ex[q]) <= 1e-10 * max(1.0, abs(cf[q]))
                ok_mc = abs(cf[q] - m) <= max(5 * se, 1e-12)
                n_checks += 2
                n_fail += (not ok_ex) + (not ok_mc)
                print("    %-10s %12.6f %12.6f %12.6f %10.6f %s" % (q, cf[q], ex[q], m, se,
                      "PASS" if ok_ex and ok_mc else "FAIL"))
            for q in ("beta_star", "beta_circ"):
                ok = abs(cf[q] - ex[q]) <= 1e-10
                n_checks += 1; n_fail += not ok
                print("    %-10s %12.6f %12.6f %12s %10s %s" % (q, cf[q], ex[q], "", "", "PASS" if ok else "FAIL"))
            if r < 1:
                ok_ex = abs(cf["slope_F"] - ex["slope_F"]) <= 1e-10
                ok_mc = abs(cf["slope_F"] - mc["slope_F"]) <= 0.005
                n_checks += 2; n_fail += (not ok_ex) + (not ok_mc)
                print("    %-10s %12.6f %12.6f %12.6f %10s %s" % ("slope F|D", cf["slope_F"], ex["slope_F"], mc["slope_F"], "",
                      "PASS" if ok_ex and ok_mc else "FAIL"))
            # realised against predicted excess: X(beta) - Pi(beta) = -2 r kappa M (2 - beta)
            print("    beta       Pi_closed    X_closed     X_exact      X_mc     X<=Pi")
            for b in betas:
                Pc = Pi(b, cf["M_AA"], cf["M_AB"], cf["M_BB"])
                Xc = Pc - 2 * r * cf["kappa_top"] * cf["M_AA"] * (2 - b)
                Xe = ex["X"](b)
                Xm = mc["X"][b]
                ok_ex = abs(Xc - Xe) <= 1e-10
                ok_mc = abs(Xc - Xm) <= 0.01 * max(Pc, 0.01) + 2e-3
                ok_le = Xc <= Pc + 1e-15
                n_checks += 3; n_fail += (not ok_ex) + (not ok_mc) + (not ok_le)
                print("    %-8.4f %10.6f %12.6f %12.6f %10.6f  %s %s" % (b, Pc, Xc, Xe, Xm, ok_le,
                      "PASS" if ok_ex and ok_mc else "FAIL"))
            # ratios realised / predicted
            for lab, b, key in (("naive", 1.0, "ratio_naive"), ("meet", 0.0, "ratio_meet"), ("W(beta*)", bs, "ratio_W_star")):
                Pc = Pi(b, cf["M_AA"], cf["M_AB"], cf["M_BB"])
                ratio_ex = ex["X"](b) / Pc
                ratio_mc = mc["X"][b] / mc["Pi"][b]
                ok = abs(cf[key] - ratio_ex) <= 1e-9 and abs(cf[key] - ratio_mc) <= 0.02
                n_checks += 1; n_fail += not ok
                print("    ratio %-9s closed %.5f exact %.5f mc %.5f %s" % (lab, cf[key], ratio_ex, ratio_mc, "PASS" if ok else "FAIL"))
            # never-worse statements in realised excess (exact route)
            x0, x1, xs = ex["X"](0.0), ex["X"](1.0), ex["X"](bs)
            ok_naive = xs <= x1 + 1e-12
            ok_meet = (xs <= x0 + 1e-12) == cf["meet_condition"]
            n_checks += 2; n_fail += (not ok_naive) + (not ok_meet)
            M, kap = cf["M_AA"], cf["kappa_top"]
            d0_closed = M * bs * (r * (cf["mse_c"] + cf["mse_top"]) / v - 1)
            d1_closed = -M * (1 - bs) * (1 - bs + 2 * r * kap)
            ok_d = abs(d0_closed - (xs - x0)) <= 1e-10 and abs(d1_closed - (xs - x1)) <= 1e-10
            n_checks += 1; n_fail += not ok_d
            print("    X(b*)-X(0): closed %.6f exact %.6f | X(b*)-X(1): closed %.6f exact %.6f %s"
                  % (d0_closed, xs - x0, d1_closed, xs - x1, "PASS" if ok_d else "FAIL"))
            print("    X(beta*)=%.6f X(meet)=%.6f X(naive)=%.6f | beta* <= naive: %s | beta* <= meet: %s (predicted %s) %s"
                  % (xs, x0, x1, xs <= x1 + 1e-12, xs <= x0 + 1e-12, cf["meet_condition"],
                     "PASS" if ok_naive and ok_meet else "FAIL"))
    print("\nchecks: %d, failed: %d" % (n_checks, n_fail))


if __name__ == "__main__":
    main()
