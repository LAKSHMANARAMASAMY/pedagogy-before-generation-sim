"""
Simulation-based design verification for
"Pedagogy Before Generation: A Pedagogically Grounded Agentic AI Framework".

Implements the learner model, the three conditions (A conventional, B LLM assistant,
C proposed framework), four ablations of C, and the mastery-update / decision /
scaffolding algorithms (Algorithms 1-4) exactly as specified in the manuscript.
All parameters are listed in PARAMS and documented in README.md.
"""
import math, random
from dataclasses import dataclass, field

TOPICS = ['Variables', 'Conditionals', 'Loops', 'Functions', 'Lists', 'Exceptions', 'Dictionaries', 'OOP']
V, CO, LO, FU, LI, EX, DI, OO = range(8)
PRE = {V: [], CO: [V], LO: [CO], FU: [CO], LI: [LO], EX: [CO, FU], DI: [LI], OO: [FU, DI]}
TOPO = [V, CO, LO, FU, LI, EX, DI, OO]   # fixed prerequisite order used by condition A
NT = 8

# intervention types: base gain g_u, best-matching mastery mu_u
INTERV = {
    'worked':    (1.00, 0.15),
    'explain':   (0.80, 0.25),
    'remediate': (0.80, 0.30),
    'hint':      (0.90, 0.40),
    'practice':  (1.00, 0.60),
    'challenge': (0.90, 0.80),
}

PARAMS = dict(
    T=96,              # activities per learner (equal budget)
    diag_cost=4,       # activities spent on the diagnostic (condition C)
    guess=0.20, slip=0.10,
    lam=0.3,           # over-assistance penalty, Eq. (6)
    p_misc=0.25,       # probability of an initial misconception per topic
    misc_pen=0.45,     # gain loss under an unrepaired misconception (multiplier 0.55)
    p_fix=0.7,         # probability a remediation repairs the misconception
    p_detect=0.6,      # probability a failure under a misconception is flagged (C)
    h=0.04,            # content-error rate (B and C)
    phi0=0.25, beta=0.5,   # forgetting and low-support retention benefit
    kappa=0.048,       # dependency rate, Eq. (7)
    topic_sd=0.22,     # topic-level heterogeneity of initial mastery
    diag_sd=0.15,      # SD of diagnostic estimation error (C)
    f0=0.30, w=0.30,   # level-match curve
    G=None,            # global gain scale (calibrated so that A reaches ~70-75%)
    theta_p=0.75, theta_m=0.80, alpha0=0.45,   # design thresholds of C (calibrated)
    choice_at=0.65,
    items=10,
)

def clip(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x

@dataclass
class Learner:
    ability: float
    eta: float
    sreg: float
    k0: list
    misc0: list
    seed: int

def make_cohort(n, seed, P):
    rng = random.Random(seed)
    out = []
    for j in range(n):
        a = rng.gauss(0, 1)
        eta = clip(0.85 + 0.15 * a + rng.gauss(0, 0.10), 0.4, 1.4)
        s = rng.betavariate(2, 2)
        k = [0.0] * NT
        for i in TOPO:
            pre = sum(k[p] for p in PRE[i]) / len(PRE[i]) if PRE[i] else 0.25
            k[i] = clip(0.17 + 0.07 * a + rng.gauss(0, P['topic_sd']) * 0.6 + 0.35 * (pre - 0.25), 0.0, 0.9)
        misc = [rng.random() < P['p_misc'] for _ in range(NT)]
        out.append(Learner(a, eta, s, k, misc, rng.randrange(1 << 30)))
    return out

def test_score(k, rng, P):
    n = P['items']; tot = 0
    for i in range(NT):
        p = P['guess'] + (1 - P['guess'] - P['slip']) * k[i]
        tot += sum(1 for _ in range(n) if rng.random() < p)
    return 100.0 * tot / (n * NT)

class State:
    def __init__(self, L, P, rng):
        self.k = list(L.k0); self.misc = list(L.misc0); self.d = 0.5
        self.gain_tot = [0.0] * NT; self.gain_low = [0.0] * NT
        self.L = L; self.P = P; self.rng = rng
        self.curve = []

    def activity(self, i, u, level, content_error_possible=True):
        """Apply one learning activity of type u at support level (1..5) on topic i; return scored response y."""
        P, rng, k = self.P, self.rng, self.k
        sigma = (level - 1) / 4.0
        g_u, mu = INTERV[u]
        phi = P['f0'] + (1 - P['f0']) * math.exp(-((k[i] - mu) / P['w']) ** 2)
        pre = PRE[i]
        rho = 0.4 + 0.6 * (sum(k[p] for p in pre) / len(pre) if pre else 1.0)
        psi = max(0.0, 1 - 2 * P['lam'] * max(0.0, sigma - (1 - k[i])))
        gain = P['G'] * g_u * self.L.eta * (1 - k[i]) * phi * rho * psi
        if self.misc[i] and u != 'remediate':
            gain *= (1 - P['misc_pen'])
        if content_error_possible and rng.random() < P['h']:
            gain = 0.0
        if u == 'remediate' and self.misc[i] and rng.random() < P['p_fix']:
            self.misc[i] = False
        k[i] = clip(k[i] + gain)
        self.gain_tot[i] += gain
        if sigma <= 0.25:
            self.gain_low[i] += gain
        self.d = clip(self.d + P['kappa'] * (sigma - (1 - k[i])))
        # scored response: support makes success easier
        p = P['guess'] + (1 - P['guess'] - P['slip']) * clip(k[i] + (1 - k[i]) * 0.6 * sigma)
        if self.misc[i]:
            p *= 0.7
        y = 1 if rng.random() < p else 0
        self.curve.append(sum(k) / NT)
        return y

    def retention_k(self):
        P = self.P; out = []
        for i in range(NT):
            eps = self.gain_low[i] / self.gain_tot[i] if self.gain_tot[i] > 0 else 0.0
            out.append(self.k[i] * (1 - P['phi0'] * (1 - P['beta'] * eps)))
        return out

# ---------------- conditions ----------------
def run_A(S):
    P, rng = S.P, S.rng
    per = P['T'] // NT
    for i in TOPO:
        for j in range(per):
            u = 'explain' if j % 2 == 0 else 'practice'
            if S.misc[i] and rng.random() < 0.15:       # occasional teacher feedback on errors
                u = 'remediate'
            S.activity(i, u, 3, content_error_possible=False)

def run_B(S):
    P, rng, L = S.P, S.rng, S.L
    for t in range(P['T']):
        if rng.random() < 0.35 + 0.5 * L.sreg:
            perceived = [S.k[i] + rng.gauss(0, 0.15) for i in range(NT)]
            i = min(range(NT), key=lambda x: perceived[x])
        else:
            i = rng.randrange(NT)
        level = 5 if rng.random() < 1 - L.sreg else 3
        u = 'explain' if rng.random() < 0.7 else 'worked'
        if S.misc[i] and rng.random() < 0.2:
            u = 'remediate'
        S.activity(i, u, level)

def plan_topic(e, P, gating=True):
    cand = sorted([i for i in range(NT) if e[i] < P['theta_m']], key=lambda i: e[i])
    if not cand:
        return None
    if gating:
        for i in cand:
            if all(e[j] >= P['theta_p'] for j in PRE[i]):
                return i
    return cand[0]

def decide(ei, flag, f):
    if flag and (f >= 1 or ei < 0.5):
        return 'remediate'
    if ei < 0.25: return 'worked'
    if ei < 0.45: return 'worked' if f >= 1 else 'hint'
    if ei < 0.70: return 'practice'
    return 'challenge'

def support_level(ei, f, c):
    b = 4 if ei < 0.2 else 3 if ei < 0.4 else 2 if ei < 0.6 else 1
    return int(clip(b + (f >= 1) + (f >= 2) - (c >= 2), 1, 5))

def run_C(S, abl=None):
    P, rng, L = S.P, S.rng, S.L
    e = [clip(S.k[i] + rng.gauss(0, P['diag_sd'])) for i in range(NT)]
    flag = [False] * NT
    f = [0] * NT; c = [0] * NT
    for _ in range(P['diag_cost']):
        S.curve.append(sum(S.k) / NT)
    for t in range(P['T'] - P['diag_cost']):
        i = plan_topic(e, P, gating=(abl != 'PR'))
        if i is None:
            i = min(range(NT), key=lambda x: e[x])
        if e[i] >= P['choice_at']:
            opts = [i] + [j for j in range(NT) if j != i and e[j] < P['theta_m'] and all(e[p] >= P['theta_p'] for p in PRE[j])]
            if len(opts) > 1 and rng.random() < 0.5:   # learner exercises bounded choice
                i = rng.choice(opts)
        if abl == 'PK':
            u = rng.choice(['explain', 'worked', 'hint', 'practice', 'challenge'])
        else:
            u = decide(e[i], flag[i], f[i])
        level = 4 if abl == 'AF' else support_level(e[i], f[i], c[i])
        y = S.activity(i, u, level)
        if abl != 'LM':
            sigma = (level - 1) / 4.0
            yhat = P['guess'] + (1 - P['guess'] - P['slip']) * e[i]
            e[i] = clip(e[i] + P['alpha0'] * (1 - 0.7 * sigma) * (y - yhat))
        if y: f[i] = 0; c[i] += 1
        else: f[i] += 1; c[i] = 0
        if u == 'remediate':
            flag[i] = S.misc[i]           # flag cleared once the misconception is repaired
        elif not y and S.misc[i] and rng.random() < P['p_detect']:
            flag[i] = True

RUNNERS = {'A': run_A, 'B': run_B, 'C': run_C}

def simulate(L, cond, P, abl=None):
    CID = {'A': 1, 'B': 2, 'C': 3}; AID = {None: 0, 'PK': 11, 'PR': 23, 'AF': 37, 'LM': 51}
    rng = random.Random(L.seed * 7919 + CID[cond] * 101 + AID[abl])
    trng = random.Random(L.seed + 17)       # common test-item stream: paired across conditions
    S = State(L, P, rng)
    pre = test_score(L.k0, random.Random(L.seed + 3), P)
    if cond == 'C':
        run_C(S, abl)
    else:
        RUNNERS[cond](S)
    post = test_score(S.k, trng, P)
    ret = test_score(S.retention_k(), random.Random(L.seed + 29), P)
    mastered = sum(1 for x in S.k if x >= P['theta_m'])
    return dict(pre=pre, post=post, ret=ret, aut=100 * (1 - S.d), mastered=mastered,
                gain=(post - pre) / (100 - pre) if pre < 100 else 0.0, curve=S.curve)
