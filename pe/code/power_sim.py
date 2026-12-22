#!/usr/bin/env python3
"""
Power and false-switching comparison of simultaneous bounds (M0, M1), pointwise bound (1.645*se),
Hansen SPA, and Romano-Wolf StepM under a single baseline (b = 5) on the DGP of calibration_sim.py.
"""
import argparse
import json
import math
import time
import numpy as np
import pandas as pd
from arch.bootstrap import SPA, StepM

from calibration_sim import (
    KMAX,
    make_params,
    gen_series,
    truth,
    stationary_idx,
    pairs_of,
    max_over_kappa,
    hac_lr,
)


def run_one_series(n, par, rho, tau, gamma, L_block, B, alpha, kappas, rng):
    K = par['K']
    b_idx = par['base'][0]
    jj, bb = pairs_of(par)  # 15 pairs (j != 5, b = 5)
    Ct, Rt, Ft = truth(par)

    s, c, f = gen_series(n, par, rho, tau, gamma, rng)
    Ch, Sh, Fh = c.mean(1), s.mean(1), f.mean(1)
    Rh = np.sqrt(Sh)

    idx = stationary_idx(n, B, L_block, rng)
    Cs = np.stack([c[k][idx].mean(1) for k in range(K)], 1)
    Ss = np.stack([s[k][idx].mean(1) for k in range(K)], 1)
    Fs = np.stack([f[k][idx].mean(1) for k in range(K)], 1)
    Rs = np.sqrt(Ss)

    dC_h, dR_h = Ch[jj] - Ch[bb], Rh[jj] - Rh[bb]
    dC_t, dR_t = Ct[jj] - Ct[bb], Rt[jj] - Rt[bb]
    dC_s, dR_s = Cs[:, jj] - Cs[:, bb], Rs[:, jj] - Rs[:, bb]

    # --- M0 ---
    vCC_0 = dC_s.var(0, ddof=1)
    vRR_0 = dR_s.var(0, ddof=1)
    vCR_0 = ((dC_s - dC_s.mean(0)) * (dR_s - dR_s.mean(0))).sum(0) / (B - 1)
    sF_0 = Fs.std(0, ddof=1)
    Tb_0 = max_over_kappa(dC_h - dC_s, dR_h - dR_s, vCC_0, vCR_0, vRR_0).max(1)
    Tb_0 = np.maximum(Tb_0, ((Fh - Fs) / sF_0).max(1))
    q0 = float(np.quantile(Tb_0, 1 - alpha))
    To_0 = float(max_over_kappa(dC_t - dC_h, dR_t - dR_h, vCC_0, vCR_0, vRR_0).max())
    To_0 = max(To_0, float(((Ft - Fh) / sF_0).max()))
    cov_0 = (To_0 <= q0)

    # --- M1 (studentized with Bartlett HAC) ---
    Lh = L_block
    psi = (s - Sh[:, None]) / (2.0 * Rh[:, None])
    dc = c[jj] - c[bb]
    dp = psi[jj] - psi[bb]
    lr, (Fc, Fp) = hac_lr([dc, dp], Lh)
    vCC_1, vRR_1, vCR_1 = lr(Fc, Fc), lr(Fp, Fp), lr(Fc, Fp)
    lrF, (FF,) = hac_lr([f], Lh)
    vF_1 = lrF(FF, FF)

    cs = np.stack([c[k][idx] for k in range(K)], 1)
    ss = np.stack([s[k][idx] for k in range(K)], 1)
    fs = np.stack([f[k][idx] for k in range(K)], 1)
    psis = (ss - Ss[:, :, None]) / (2.0 * Rs[:, :, None])
    dcs = cs[:, jj, :] - cs[:, bb, :]
    dps = psis[:, jj, :] - psis[:, bb, :]
    lr2, (Fc2, Fp2) = hac_lr([dcs, dps], Lh)
    vCC_s, vRR_s, vCR_s = lr2(Fc2, Fc2), lr2(Fp2, Fp2), lr2(Fc2, Fp2)
    lrF2, (FF2,) = hac_lr([fs], Lh)
    vF_s = lrF2(FF2, FF2)

    Tb_1 = max_over_kappa(dC_h - dC_s, dR_h - dR_s, vCC_s, vCR_s, vRR_s).max(1)
    Tb_1 = np.maximum(Tb_1, ((Fh - Fs) / np.sqrt(np.maximum(vF_s, 1e-300))).max(1))
    q1 = float(np.quantile(Tb_1, 1 - alpha))
    To_1 = float(max_over_kappa(dC_t - dC_h, dR_t - dR_h, vCC_1, vCR_1, vRR_1).max())
    To_1 = max(To_1, float(((Ft - Fh) / np.sqrt(np.maximum(vF_1, 1e-300))).max()))
    cov_1 = (To_1 <= q1)

    out = {'cov_M0': cov_0, 'cov_M1': cov_1, 'q_M0': q0, 'q_M1': q1, 'kappas': {}}

    for kap in kappas:
        D_true = dC_t + kap * dR_t
        is_better = D_true < 0.0
        is_not_better = ~is_better

        D_hat = dC_h + kap * dR_h
        se0 = np.sqrt(np.maximum(vCC_0 + 2.0 * kap * vCR_0 + kap * kap * vRR_0, 1e-300))
        se1 = np.sqrt(np.maximum(vCC_1 + 2.0 * kap * vCR_1 + kap * kap * vRR_1, 1e-300))

        adm_pw = (D_hat + 1.645 * se0) < 0.0
        adm_m0 = (D_hat + q0 * se0) < 0.0
        adm_m1 = (D_hat + q1 * se1) < 0.0

        # Hourly linearized losses: L_{k,t} = c_{k,t} + kap * (Rh_k + psi_{k,t})
        L_mat = c + kap * (Rh[:, None] + psi)  # (K, n)
        bench = L_mat[b_idx]
        models_df = pd.DataFrame({int(j): L_mat[j] for j in jj})

        s_seed = int(rng.integers(0, 2**31 - 1))
        spa = SPA(
            bench,
            models_df,
            block_size=L_block,
            reps=B,
            bootstrap='stationary',
            studentize=True,
            seed=s_seed,
        )
        spa.compute()
        spa_rej = bool(spa.pvalues['consistent'] < alpha)

        sm_seed = int(rng.integers(0, 2**31 - 1))
        sm = StepM(
            bench,
            models_df,
            size=alpha,
            block_size=L_block,
            reps=B,
            bootstrap='stationary',
            studentize=True,
            seed=sm_seed,
        )
        sm.compute()
        sup_set = set(sm.superior_models)
        adm_sm = np.array([int(j) in sup_set for j in jj], dtype=bool)

        def metrics(adm):
            pw_hit = bool(np.any(adm & is_better)) if np.any(is_better) else False
            fp_hit = bool(np.any(adm & is_not_better)) if np.any(is_not_better) else False
            return pw_hit, fp_hit

        out['kappas'][str(kap)] = {
            'PW': metrics(adm_pw),
            'M0': metrics(adm_m0),
            'M1': metrics(adm_m1),
            'StepM': metrics(adm_sm),
            'SPA_rej': spa_rej,
        }
    return out


def run_scenario(n, rho, tau, gamma, L_block, nser, B, alpha, kappas, seed):
    par = make_params(K=16, base_idx=(5,))
    rng = np.random.default_rng(seed)

    cov0, cov1, q0s, q1s = [], [], [], []
    agg = {
        str(k): {
            m: {'pow': [], 'fp': []} for m in ('PW', 'M0', 'M1', 'StepM')
        }
        for k in kappas
    }
    spa_rejs = {str(k): [] for k in kappas}

    t0 = time.time()
    for i in range(nser):
        r = run_one_series(n, par, rho, tau, gamma, L_block, B, alpha, kappas, rng)
        cov0.append(r['cov_M0'])
        cov1.append(r['cov_M1'])
        q0s.append(r['q_M0'])
        q1s.append(r['q_M1'])
        for k in kappas:
            ks = str(k)
            for m in ('PW', 'M0', 'M1', 'StepM'):
                pw_hit, fp_hit = r['kappas'][ks][m]
                agg[ks][m]['pow'].append(pw_hit)
                agg[ks][m]['fp'].append(fp_hit)
            spa_rejs[ks].append(r['kappas'][ks]['SPA_rej'])
        if (i + 1) % 40 == 0 or (i + 1) == nser:
            print(f"  rho={rho}: {i+1}/{nser} done ({time.time()-t0:.1f}s)", flush=True)

    def stat(arr):
        p = float(np.mean(arr))
        se = float(math.sqrt(p * (1.0 - p) / len(arr)))
        return {'rate': p, 'pct': round(p * 100.0, 1), 'se_pp': round(se * 100.0, 2)}

    res = {
        'rho': rho,
        'n': n,
        'tau': tau,
        'gamma': gamma,
        'L': L_block,
        'B': B,
        'nser': nser,
        'alpha': alpha,
        'sec': round(time.time() - t0, 1),
        'cov_M0': stat(cov0),
        'cov_M1': stat(cov1),
        'q_M0_med': round(float(np.median(q0s)), 3),
        'q_M1_med': round(float(np.median(q1s)), 3),
        'kappas': {},
    }
    for k in kappas:
        ks = str(k)
        res['kappas'][ks] = {
            m: {'power': stat(agg[ks][m]['pow']), 'false_switch': stat(agg[ks][m]['fp'])}
            for m in ('PW', 'M0', 'M1', 'StepM')
        }
        res['kappas'][ks]['SPA'] = {'reject': stat(spa_rejs[ks])}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=336)
    ap.add_argument('--rho', type=float, nargs='+', default=[0.0, 0.30, 0.75])
    ap.add_argument('--tau', type=float, default=1.0)
    ap.add_argument('--gamma', type=float, default=0.995)
    ap.add_argument('--L', type=int, default=12)
    ap.add_argument('--nser', type=int, default=240)
    ap.add_argument('--B', type=int, default=399)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--kappas', type=float, nargs='+', default=[0.01, 0.05])
    ap.add_argument('--seed', type=int, default=20261219)
    ap.add_argument('--out', default='power_sim_results.json')
    a = ap.parse_args()

    rows = []
    for idx, rho in enumerate(a.rho):
        r = run_scenario(a.n, rho, a.tau, a.gamma, a.L, a.nser, a.B, a.alpha, a.kappas, a.seed + idx * 1000)
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
