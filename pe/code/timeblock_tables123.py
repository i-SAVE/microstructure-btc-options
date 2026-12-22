#!/usr/bin/env python3
"""
Verify exact reproduction of Tables 1-3 point estimates from the repository pipeline,
and compute stationary time-block bootstrap CIs (1999 reps, mean block 12h, common UTC hours)
for Tables 1, 2, and 3.
"""
import json
import os
import sys
import numpy as np
import pandas as pd

ROOT = sys.argv[1]
D = os.path.join(ROOT, 'data')
D_ORIG = os.path.join(ROOT, 'data_orig')
sys.path.insert(0, os.path.join(ROOT, 'code'))
sys.argv = [sys.argv[0], ROOT]

import backtest as bt


def stationary_idx(n, B, L, rng):
    starts = rng.integers(n, size=(B, n))
    restart = rng.random((B, n)) < 1.0 / L
    restart[:, 0] = True
    idx = starts.copy()
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def boot_rmse_by_hour(times, err2_dict, B=1999, L=12, seed=42):
    """Stationary bootstrap over sorted unique UTC hours."""
    u_times = np.sort(pd.unique(times))
    n = len(u_times)
    t_code = pd.Categorical(times, categories=u_times, ordered=True).codes
    cnt = np.bincount(t_code, minlength=n).astype(float)
    ss = {k: np.bincount(t_code, weights=v, minlength=n) for k, v in err2_dict.items()}
    rng = np.random.default_rng(seed)
    idx = stationary_idx(n, B, L, rng)
    cnt_b = cnt[idx].sum(axis=1)
    R_b = {k: np.sqrt(ss[k][idx].sum(axis=1) / cnt_b) for k in err2_dict}
    point = {k: float(np.sqrt(ss[k].sum() / cnt.sum())) for k in err2_dict}
    return point, R_b, n


def ci95(arr):
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]


def main():
    # 1. Verify exact reproduction against data_orig and manuscript Tables 1-3
    est_new = json.load(open(os.path.join(D, 'estimation_results.json')))
    est_orig = json.load(open(os.path.join(D_ORIG, 'estimation_results.json')))
    mid_new = json.load(open(os.path.join(D, 'estimation_mid_results.json')))
    mid_orig = json.load(open(os.path.join(D_ORIG, 'estimation_mid_results.json')))
    bt_new = json.load(open(os.path.join(D, 'backtest_results.json')))
    bt_orig = json.load(open(os.path.join(D_ORIG, 'backtest_results.json')))
    ext_new = json.load(open(os.path.join(D, 'extra_results.json')))
    ext_orig = json.load(open(os.path.join(D_ORIG, 'extra_results.json')))

    mismatches = []
    # Check Table 1 mark IV (3 dp)
    ms_t1_mark = {'BS': 0.156, 'PARAM': 0.088, 'GB_GEO': 0.066, 'RF_GEO': 0.065, 'RF_MICRO': 0.063, 'RF_LEAK': 0.050}
    for m, exp in ms_t1_mark.items():
        got = round(est_new['estimation'][m]['rmse_test'], 3)
        orig = round(est_orig['estimation'][m]['rmse_test'], 3)
        if got != exp or got != orig:
            mismatches.append(f"T1 mark {m}: got={got}, orig={orig}, exp={exp}")
    # Check Table 1 quote IV (3 dp)
    ms_t1_mid = {'BS': 0.295, 'PARAM': 0.266, 'GB_GEO': 0.182, 'RF_GEO': 0.276, 'RF_MICRO': 0.146, 'RF_LEAK': 0.137}
    for m, exp in ms_t1_mid.items():
        got = round(mid_new['estimation'][m]['rmse_test'], 3)
        orig = round(mid_orig['estimation'][m]['rmse_test'], 3)
        if got != exp or got != orig:
            mismatches.append(f"T1 quote {m}: got={got}, orig={orig}, exp={exp}")
    # Check Table 2 diffs
    t2_checks = [
        ('mark RF_GEO-RF_MICRO', round(est_new['estimation']['RF_GEO']['rmse_test'] - est_new['estimation']['RF_MICRO']['rmse_test'], 3), 0.002),
        ('mark RF_GEO-RF_GEO_RV', round(ext_new['ablation']['RF_GEO_RV']['gain_vs_RF_GEO'], 4), 0.0012),
        ('mark RF_GEO-RF_GEO_LIQ', round(ext_new['ablation']['RF_GEO_LIQ']['gain_vs_RF_GEO'], 3), -0.013),
        ('quote GB_GEO-RF_MICRO', round(mid_new['estimation']['GB_GEO']['rmse_test'] - mid_new['estimation']['RF_MICRO']['rmse_test'], 3), 0.036),
    ]
    for name, got, exp in t2_checks:
        if got != exp:
            mismatches.append(f"T2 {name}: got={got}, exp={exp}")
    # Check Table 3 (fee=2.5)
    ms_t3 = {
        'hourly': (99.3, 69.82, 1540),
        'leland': (99.3, 69.82, 1507),
        'threshold': (4.6, 70.05, 599),
        'band': (9.9, 70.45, 305),
        'ww': (10.3, 70.62, 300),
        'adaptive': (2.5, 70.67, 388),
    }
    for fam, (sh_e, rmse_e, cost_e) in ms_t3.items():
        t = bt_new['policies']['2.5'][fam]['test']
        if round(t['share'] * 100, 1) != sh_e or round(t['rmse'], 2) != rmse_e or round(t['cost']) != cost_e:
            mismatches.append(f"T3 {fam}: got=({round(t['share']*100,1)}, {round(t['rmse'],2)}, {round(t['cost'])}) exp=({sh_e}, {rmse_e}, {cost_e})")

    print("Mismatches:", mismatches if mismatches else "NONE (exact match to last digit!)")

    # 2. Stationary time-block bootstrap (B=1999, L=12h) for Tables 1, 2, 3
    panel = pd.read_parquet(os.path.join(D, 'panel.parquet'))
    te = panel[panel.split == 'test'].reset_index(drop=True)
    preds_mark = pd.read_parquet(os.path.join(D, 'preds_test.parquet'))
    te_m = te.merge(preds_mark, on=['symbol', 'time'], how='inner')

    mark_models = ['BS', 'PARAM', 'GB_GEO', 'RF_GEO', 'RF_MICRO', 'RF_LEAK', 'RF_GEO_RV', 'RF_GEO_LIQ']
    err2_mark = {m: (te_m['iv_' + m].values - te_m['iv'].values) ** 2 for m in mark_models}
    pt_mark, Rb_mark, n_h_mark = boot_rmse_by_hour(te_m['time'].values, err2_mark, B=1999, L=12, seed=42)

    # Quote IV
    preds_mid = pd.read_parquet(os.path.join(D, 'preds_test_mid.parquet'))
    # Recover iv_mid exactly as in estimation_mid.py
    from scipy.stats import norm
    def bsp(S, K, T, s, call):
        s = np.maximum(s, 1e-6)
        d1 = (np.log(S / K) + 0.5 * s * s * T) / (s * np.sqrt(T))
        d2 = d1 - s * np.sqrt(T)
        return np.where(call == 1, S * norm.cdf(d1) - K * norm.cdf(d2), K * norm.cdf(-d2) - S * norm.cdf(-d1))
    S, K, T, c, m = te.S.values, te.K.values, te['T'].values, te.call.values, te.mid.values
    lo, hi = np.full(len(te), 1e-4), np.full(len(te), 3.0)
    ok = ((bsp(S, K, T, lo, c) - m) < 0) & ((bsp(S, K, T, hi, c) - m) > 0)
    for _ in range(60):
        md = 0.5 * (lo + hi)
        f = bsp(S, K, T, md, c) - m
        lo = np.where(f < 0, md, lo)
        hi = np.where(f >= 0, md, hi)
    te_q = te.copy()
    te_q['iv_mid'] = np.where(ok, 0.5 * (lo + hi), np.nan)
    te_q = te_q[np.isfinite(te_q.iv_mid)].merge(preds_mid, on=['symbol', 'time'], how='inner')
    mid_models = ['BS', 'PARAM', 'GB_GEO', 'RF_GEO', 'RF_MICRO', 'RF_LEAK']
    err2_mid = {m: (te_q['ivq_' + m].values - te_q['iv_mid'].values) ** 2 for m in mid_models}
    pt_mid, Rb_mid, n_h_mid = boot_rmse_by_hour(te_q['time'].values, err2_mid, B=1999, L=12, seed=42)

    # Table 3 hedging policies
    Xt = bt.prepare('test')
    pol_cfg = bt_new['policies']['2.5']
    fams = ['hourly', 'leland', 'threshold', 'band', 'ww', 'adaptive']
    outs = {fam: bt.run_policy(Xt, fam, pol_cfg[fam]['params'], 2.5) for fam in fams}
    step_times = Xt['time'][Xt['hasnext']]
    u_times = np.sort(pd.unique(step_times))
    n_h_hed = len(u_times)
    t_code = pd.Categorical(step_times, categories=u_times, ordered=True).codes
    cnt = np.bincount(t_code, minlength=n_h_hed).astype(float)
    ss = {fam: np.bincount(t_code, weights=outs[fam]['pnl'] ** 2, minlength=n_h_hed) for fam in fams}
    cs = {fam: np.bincount(t_code, weights=outs[fam]['cost'], minlength=n_h_hed) for fam in fams}
    rng = np.random.default_rng(42)
    idx = stationary_idx(n_h_hed, 1999, 12, rng)
    cnt_b = cnt[idx].sum(axis=1)
    R_h = {fam: np.sqrt(ss[fam][idx].sum(axis=1) / cnt_b) for fam in fams}
    C_h = {fam: cs[fam][idx].sum(axis=1) for fam in fams}

    out = {
        'exact_match': len(mismatches) == 0,
        'mismatches': mismatches,
        'n_hours': {'mark': n_h_mark, 'mid': n_h_mid, 'hedge': n_h_hed},
        'table1': {
            m: {
                'mark_point': pt_mark[m],
                'mark_ci_tb': ci95(Rb_mark[m]),
                'mid_point': pt_mid[m],
                'mid_ci_tb': ci95(Rb_mid[m]),
            }
            for m in ['BS', 'PARAM', 'GB_GEO', 'RF_GEO', 'RF_MICRO', 'RF_LEAK']
        },
        'table2': {
            'mark_RF_GEO_minus_RF_MICRO': {
                'point': pt_mark['RF_GEO'] - pt_mark['RF_MICRO'],
                'ci_tb': ci95(Rb_mark['RF_GEO'] - Rb_mark['RF_MICRO']),
            },
            'mark_RF_GEO_minus_RF_GEO_RV': {
                'point': pt_mark['RF_GEO'] - pt_mark['RF_GEO_RV'],
                'ci_tb': ci95(Rb_mark['RF_GEO'] - Rb_mark['RF_GEO_RV']),
            },
            'mark_RF_GEO_minus_RF_GEO_LIQ': {
                'point': pt_mark['RF_GEO'] - pt_mark['RF_GEO_LIQ'],
                'ci_tb': ci95(Rb_mark['RF_GEO'] - Rb_mark['RF_GEO_LIQ']),
            },
            'mid_GB_GEO_minus_RF_MICRO': {
                'point': pt_mid['GB_GEO'] - pt_mid['RF_MICRO'],
                'ci_tb': ci95(Rb_mid['GB_GEO'] - Rb_mid['RF_MICRO']),
            },
        },
        'table3': {},
        'sanity_checks_3_6': {
            'mid_RF_MICRO_minus_RF_GEO': {
                'point': pt_mid['RF_MICRO'] - pt_mid['RF_GEO'],
                'ci_tb': ci95(Rb_mid['RF_MICRO'] - Rb_mid['RF_GEO']),
            },
            'band_minus_hourly': {
                'point': float(np.sqrt(ss['band'].sum()/cnt.sum()) - np.sqrt(ss['hourly'].sum()/cnt.sum())),
                'ci_tb': ci95(R_h['band'] - R_h['hourly']),
            },
        },
    }
    pt_r = {fam: float(np.sqrt(ss[fam].sum() / cnt.sum())) for fam in fams}
    pt_c = {fam: float(cs[fam].sum()) for fam in fams}
    for fam in fams:
        entry = {
            'rmse': pt_r[fam],
            'rmse_ci_tb': ci95(R_h[fam]),
            'cost': pt_c[fam],
        }
        if fam != 'adaptive':
            entry['diff_vs_adaptive'] = pt_r[fam] - pt_r['adaptive']
            entry['diff_vs_adaptive_ci_tb'] = ci95(R_h[fam] - R_h['adaptive'])
            entry['cost_ratio_vs_adaptive'] = pt_c[fam] / pt_c['adaptive']
            entry['cost_ratio_vs_adaptive_ci_tb'] = ci95(C_h[fam] / C_h['adaptive'])
        out['table3'][fam] = entry

    out_path = os.path.join(D, 'timeblock_cis.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
