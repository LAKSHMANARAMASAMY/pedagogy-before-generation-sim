"""Run the complete experiment and write results.json. Usage: python run_all.py"""
import json, statistics as st, itertools, math
from scipy import stats
from sim import PARAMS, make_cohort, simulate

CAL_SEED, EVAL_SEED, REP_SEEDS = 1001, 2026, [3101, 3202, 3303, 3404, 3505]
N_CAL, N_EVAL = 300, 500
TARGET_A = 72.5

def run(cohort, cond, P, abl=None):
    return [simulate(L, cond, P, abl) for L in cohort]

def mean(rs, key): return st.mean(r[key] for r in rs)
def sd(rs, key): return st.stdev(r[key] for r in rs)

def paired(x, y):
    d = [a - b for a, b in zip(x, y)]
    m, s, n = st.mean(d), st.stdev(d), len(d)
    se = s / math.sqrt(n); tcrit = stats.t.ppf(0.975, n - 1)
    t = stats.ttest_rel(x, y); w = stats.wilcoxon(x, y)
    return dict(diff=m, lo=m - tcrit * se, hi=m + tcrit * se, dz=m / s if s > 0 else 0.0,
                p_t=float(t.pvalue), p_w=float(w.pvalue))

def main():
    P = dict(PARAMS)
    cal = make_cohort(N_CAL, CAL_SEED, P)
    # Step 1: gain scale G so that condition A (independent of C) reaches ~72.5% on the calibration cohort
    best = None
    for G in [round(0.18 + 0.005 * j, 3) for j in range(21)]:
        P['G'] = G
        a = mean(run(cal, 'A', P), 'post')
        if best is None or abs(a - TARGET_A) < abs(best[1] - TARGET_A):
            best = (G, a)
    P['G'] = best[0]
    # Step 2: design thresholds of C by grid search on the calibration cohort (maximize mean post-test)
    grid = []
    for tp, tm, a0 in itertools.product([0.60, 0.65, 0.70, 0.75, 0.80], [0.75, 0.80, 0.85, 0.90], [0.30, 0.45, 0.60]):
        Q = dict(P, theta_p=tp, theta_m=tm, alpha0=a0)
        grid.append((mean(run(cal, 'C', Q), 'post'), tp, tm, a0))
    grid.sort(reverse=True)
    _, P['theta_p'], P['theta_m'], P['alpha0'] = grid[0]
    calib = dict(G=P['G'], A_post_cal=best[1], theta_p=P['theta_p'], theta_m=P['theta_m'], alpha0=P['alpha0'],
                 top5=[list(g) for g in grid[:5]])

    # Step 3: held-out evaluation cohort
    ev = make_cohort(N_EVAL, EVAL_SEED, P)
    R = {c: run(ev, c, P) for c in 'ABC'}
    keys = ['pre', 'post', 'gain', 'ret', 'aut', 'mastered']
    desc = {c: {k: [mean(R[c], k), sd(R[c], k)] for k in keys} for c in 'ABC'}
    contrasts = {}
    for k in ['post', 'ret', 'aut']:
        for o in 'AB':
            contrasts[f'{k}_C-{o}'] = paired([r[k] for r in R['C']], [r[k] for r in R[o]])
    curves = {c: [st.mean(r['curve'][t] for r in R[c]) for t in range(P['T'])] for c in 'ABC'}
    curves_sd = {c: [st.stdev(r['curve'][t] for r in R[c]) for t in range(P['T'])] for c in 'ABC'}
    # terciles by pre-test
    order = sorted(range(N_EVAL), key=lambda j: R['A'][j]['pre'])
    terc = [order[:N_EVAL // 3], order[N_EVAL // 3: 2 * N_EVAL // 3], order[2 * N_EVAL // 3:]]
    tercile = {c: [[st.mean(R[c][j]['post'] - R[c][j]['pre'] for j in g),
                    1.96 * st.stdev(R[c][j]['post'] - R[c][j]['pre'] for j in g) / math.sqrt(len(g))] for g in terc] for c in 'ABC'}
    # Step 4: ablations
    abl = {}
    for a in ['PK', 'PR', 'AF', 'LM']:
        Ra = run(ev, 'C', P, a)
        abl[a] = dict(post=mean(Ra, 'post'), ret=mean(Ra, 'ret'), aut=mean(Ra, 'aut'),
                      post_sd=sd(Ra, 'post'), full_minus=paired([r['post'] for r in R['C']], [r['post'] for r in Ra]))
    # Step 5: replicate cohorts
    reps = []
    for s in REP_SEEDS:
        co = make_cohort(N_EVAL, s, P)
        reps.append({c: mean(run(co, c, P), 'post') for c in 'ABC'})
    # Step 6: sensitivity
    sens = {}
    for name, key, vals in [('lam', 'lam', [0.0, 0.15, 0.3, 0.45, 0.6]),
                            ('hetero', 'topic_sd', [0.12, 0.17, 0.22, 0.27, 0.32]),
                            ('diag', 'diag_sd', [0.05, 0.15, 0.25, 0.35]),
                            ('cerr', 'h', [0.0, 0.04, 0.08, 0.12, 0.16])]:
        rows = []
        for v in vals:
            Q = dict(P, **{key: v})
            co = make_cohort(N_EVAL, EVAL_SEED, Q) if key == 'topic_sd' else ev
            rows.append([v] + [mean(run(co, c, Q), 'post') for c in 'ABC'])
        sens[name] = rows
    out = dict(params={k: v for k, v in P.items()}, calibration=calib, desc=desc, contrasts=contrasts,
               curves=curves, curves_sd=curves_sd, tercile=tercile, ablation=abl, replicates=reps, sensitivity=sens)
    json.dump(out, open('results.json', 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ['calibration', 'desc', 'contrasts', 'ablation', 'replicates', 'sensitivity']}, indent=1))

if __name__ == '__main__':
    main()
