#!/usr/bin/env python3
"""
Simulation of the joint coverage of simultaneous upper bounds for hedging-rule switching.

Purpose: diagnose WHY the simultaneous bound of section 2.9 under-covers (Table 8 of the manuscript) and test
a studentized alternative. The data-generating process (DGP) below is OUR OWN, explicitly specified here;
it is NOT the (unpublished) DGP behind Table 8 of the manuscript.

Objects
-------
K rules, per-hour series (n hours):  s_{k,t} squared hedging error, c_{k,t} cost, f_{k,t} share of trading steps.
Criterion  Phi_k(kappa) = C_k + kappa * R_k,  C_k = mean(c), R_k = sqrt(mean(s)).
Pairs (j, b): candidate j vs baseline b in a set of B baselines.  Contrast  D_jb(kappa) = (C_j-C_b) + kappa (R_j-R_b).
Upper bound  U_jb(kappa) = D^_jb(kappa) + q * se_jb(kappa),  se^2 = vCC + 2 kappa vCR + kappa^2 vRR.
Share bound  F^_j + q * se_F,j.
Joint event (coverage): all upper bounds >= truth, for all pairs, all kappa in [0, kmax], all shares.
q = (1-alpha)-quantile of the maximum (over pairs, kappa, shares) of the standardized one-sided deviation (theta^ - theta*)/se.

Methods
-------
M0  manuscript-style: bootstrap covariance (fixed, from the replicate cloud) used for standardization.
M1  studentized (bootstrap-t): every replicate is standardized by its OWN long-run (Bartlett-HAC) standard error
    computed on the delta-method influence series of the replicate; the bound uses the HAC se of the sample.
Both use the same stationary-bootstrap resampling of hours (mean block length L), paired across rules.
"""
import numpy as np, sys, json, time, argparse
from scipy.special import ndtr

KMAX = 0.20


def make_params(K=16, base_idx=(3, 5, 7)):
    x = np.arange(K) / (K - 1)
    C = 0.011 + 0.046 * x                       # costs per step: rises with tightness
    R = 70.62 - 0.80 * (1 - (1 - x) ** 2)       # RMSE: falls with diminishing returns
    a = -2.0 + 4.3 * x                          # share of trading steps: probit location
    return dict(K=K, C=C, R=R, a=a, b=0.5, base=list(base_idx))


def gen_series(n, par, rho, tau, gamma, rng, cc_corr=None):
    """Return s (K,n), c (K,n), f (K,n).  Log-normal s and c, bounded share f in (0,1)."""
    K = par['K']
    if cc_corr is None:
        cc_corr = np.array([[1, .6, .5], [.6, 1, .7], [.5, .7, 1.]])
    Lc = np.linalg.cholesky(cc_corr)

    def ar1(shape_first, n):
        e = rng.standard_normal(shape_first + (n,))
        out = np.empty_like(e)
        out[..., 0] = e[..., 0]
        sq = np.sqrt(1 - rho ** 2)
        for t in range(1, n):
            out[..., t] = rho * out[..., t - 1] + sq * e[..., t]
        return out

    fc = np.einsum('ij,jt->it', Lc, ar1((3,), n))           # common, channels x n
    g = np.einsum('ij,jkt->ikt', Lc, ar1((3, K), n))        # idiosyncratic
    z = np.sqrt(gamma) * fc[:, None, :] + np.sqrt(1 - gamma) * g   # 3 x K x n, unit variance
    # log-normal squared error with mean R_k^2, log-normal cost with mean C_k
    s = np.exp(np.log(par['R'][:, None] ** 2) - tau ** 2 / 2 + tau * z[0])
    tau_c = 1.0
    c = np.exp(np.log(par['C'][:, None]) - tau_c ** 2 / 2 + tau_c * z[1])
    f = ndtr(par['a'][:, None] + par['b'] * z[2])
    return s, c, f


def truth(par):
    Fm = ndtr(par['a'] / np.sqrt(1 + par['b'] ** 2))
    return par['C'], par['R'], Fm


def stationary_idx(n, B, L, rng):
    starts = rng.integers(n, size=(B, n))
    restart = rng.random((B, n)) < 1.0 / L
    restart[:, 0] = True
    idx = starts.copy()
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def pairs_of(par):
    K = par['K']
    P = [(j, b) for b in par['base'] for j in range(K) if j != b]
    return np.array([p[0] for p in P]), np.array([p[1] for p in P])


def max_over_kappa(A, Bc, vCC, vCR, vRR, kmax=KMAX):
    """max_{kappa in [0,kmax]} (A + Bc*kappa)/sqrt(vCC + 2 kappa vCR + kappa^2 vRR); arrays broadcast."""
    def f(k):
        v = vCC + 2 * k * vCR + k * k * vRR
        return (A + Bc * k) / np.sqrt(np.maximum(v, 1e-300))
    out = np.maximum(f(0.0), f(kmax))
    den = Bc * vCR - A * vRR
    with np.errstate(divide='ignore', invalid='ignore'):
        ks = (A * vCR - Bc * vCC) / den
    ok = np.isfinite(ks) & (ks > 0) & (ks < kmax)
    ks = np.where(ok, ks, 0.0)
    fk = f(ks)
    return np.where(ok, np.maximum(out, fk), out)


def hac_lr(xs, L):
    """long-run (co)variances (Bartlett, bandwidth L) of the MEAN of row-vectors; xs: list of arrays (...,n).
    Returns dict of LR covariance of the sample mean = (1/n) * sum_l w_l gamma_l."""
    n = xs[0].shape[-1]
    nf = 2 * n
    F = [np.fft.rfft(x - x.mean(-1, keepdims=True), nf, axis=-1) for x in xs]
    w = np.ones(L + 1)
    w[1:] = 1 - np.arange(1, L + 1) / (L + 1)
    w[1:] *= 2

    def lr(Fa, Fb):
        S = Fa * np.conj(Fb)
        g = np.fft.irfft(S, nf, axis=-1)[..., :L + 1] / n          # gamma_l = sum x_t y_{t+l} / n ... (sym. below)
        S2 = np.conj(Fa) * Fb
        g2 = np.fft.irfft(S2, nf, axis=-1)[..., :L + 1] / n
        gs = 0.5 * (g + g2)
        gs[..., 0] = g[..., 0]
        return (gs * w).sum(-1) / n
    return lr, F


def run_series(n, par, rho, tau, gamma, L_block, B, alpha, rng, L_hac=None, methods=('M0', 'M1')):
    K = par['K']
    jj, bb = pairs_of(par)
    Ct, Rt, Ft = truth(par)
    s, c, f = gen_series(n, par, rho, tau, gamma, rng)
    Ch, Sh, Fh = c.mean(1), s.mean(1), f.mean(1)
    Rh = np.sqrt(Sh)
    idx = stationary_idx(n, B, L_block, rng)
    res = {}
    # resampled sample means, shape (B, K)
    Cs = np.stack([c[k][idx].mean(1) for k in range(K)], 1)
    Ss = np.stack([s[k][idx].mean(1) for k in range(K)], 1)
    Fs = np.stack([f[k][idx].mean(1) for k in range(K)], 1)
    Rs = np.sqrt(Ss)
    dC_h, dR_h = Ch[jj] - Ch[bb], Rh[jj] - Rh[bb]
    dC_t, dR_t = Ct[jj] - Ct[bb], Rt[jj] - Rt[bb]
    dC_s, dR_s = Cs[:, jj] - Cs[:, bb], Rs[:, jj] - Rs[:, bb]           # (B,P)

    # ---------------- M0
    if 'M0' in methods:
        vCC = dC_s.var(0, ddof=1)
        vRR = dR_s.var(0, ddof=1)
        vCR = ((dC_s - dC_s.mean(0)) * (dR_s - dR_s.mean(0))).sum(0) / (B - 1)
        sF = Fs.std(0, ddof=1)
        Tb = max_over_kappa(dC_h - dC_s, dR_h - dR_s, vCC, vCR, vRR).max(1)
        Tb = np.maximum(Tb, ((Fh - Fs) / sF).max(1))
        q = np.quantile(Tb, 1 - alpha)
        To = max_over_kappa(dC_t - dC_h, dR_t - dR_h, vCC, vCR, vRR).max()
        To = max(To, ((Ft - Fh) / sF).max())
        res['M0'] = (To <= q, q)
    # ---------------- M1  (bootstrap-t with replicate-specific HAC se)
    if 'M1' in methods:
        Lh = L_hac or L_block
        # sample se from influence series
        psi = (s - Sh[:, None]) / (2 * Rh[:, None])                      # (K,n)
        dc = c[jj] - c[bb]                                              # (P,n)
        dp = psi[jj] - psi[bb]
        lr, (Fc, Fp) = hac_lr([dc, dp], Lh)
        vCC_h, vRR_h, vCR_h = lr(Fc, Fc), lr(Fp, Fp), lr(Fc, Fp)
        lrF, (FF,) = hac_lr([f], Lh)
        vF_h = lrF(FF, FF)                                              # (K,)
        # replicate se
        cs = np.stack([c[k][idx] for k in range(K)], 1)                 # (B,K,n)
        ss = np.stack([s[k][idx] for k in range(K)], 1)
        fs = np.stack([f[k][idx] for k in range(K)], 1)
        psis = (ss - Ss[:, :, None]) / (2 * Rs[:, :, None])
        dcs = cs[:, jj, :] - cs[:, bb, :]                                # (B,P,n)
        dps = psis[:, jj, :] - psis[:, bb, :]
        lr2, (Fc2, Fp2) = hac_lr([dcs, dps], Lh)
        vCC_s, vRR_s, vCR_s = lr2(Fc2, Fc2), lr2(Fp2, Fp2), lr2(Fc2, Fp2)  # (B,P)
        lrF2, (FF2,) = hac_lr([fs], Lh)
        vF_s = lrF2(FF2, FF2)                                            # (B,K)
        Tb = max_over_kappa(dC_h - dC_s, dR_h - dR_s, vCC_s, vCR_s, vRR_s).max(1)
        Tb = np.maximum(Tb, ((Fh - Fs) / np.sqrt(np.maximum(vF_s, 1e-300))).max(1))
        q = np.quantile(Tb, 1 - alpha)
        To = max_over_kappa(dC_t - dC_h, dR_t - dR_h, vCC_h, vCR_h, vRR_h).max()
        To = max(To, ((Ft - Fh) / np.sqrt(vF_h)).max())
        res['M1'] = (To <= q, q)
    return res


def scenario(n, rho, tau, gamma, L_block, nser, B, alpha, seed, methods=('M0', 'M1'), L_hac=None):
    par = make_params()
    rng = np.random.default_rng(seed)
    cov = {m: [] for m in methods}
    qs = {m: [] for m in methods}
    for i in range(nser):
        r = run_series(n, par, rho, tau, gamma, L_block, B, alpha, rng, L_hac, methods)
        for m in methods:
            cov[m].append(r[m][0]); qs[m].append(r[m][1])
    out = {}
    for m in methods:
        p = float(np.mean(cov[m]))
        out[m] = dict(cover=p, se=float(np.sqrt(p * (1 - p) / nser)), q_med=float(np.median(qs[m])))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=336)
    ap.add_argument('--rho', type=float, nargs='+', default=[0.0, 0.3, 0.75, 0.9])
    ap.add_argument('--tau', type=float, nargs='+', default=[1.0])
    ap.add_argument('--gamma', type=float, default=0.995)
    ap.add_argument('--L', type=int, nargs='+', default=[12])
    ap.add_argument('--nser', type=int, default=240)
    ap.add_argument('--B', type=int, default=399)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=20261207)
    ap.add_argument('--methods', nargs='+', default=['M0', 'M1'])
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    rows = []
    for tau in a.tau:
        for rho in a.rho:
            for L in a.L:
                t0 = time.time()
                r = scenario(a.n, rho, tau, a.gamma, L, a.nser, a.B, a.alpha, a.seed, tuple(a.methods))
                row = dict(n=a.n, rho=rho, tau=tau, gamma=a.gamma, L=L, nser=a.nser, B=a.B, **{f'{m}_cover': r[m]['cover'] for m in r},
                           **{f'{m}_q': r[m]['q_med'] for m in r}, sec=round(time.time() - t0, 1))
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    if a.out:
        json.dump(rows, open(a.out, 'w'), ensure_ascii=False, indent=1)
