"""Reproduce the result tables (6-12, F1-F4) and result figures (4-6) of the revised paper from stored results.

    python reproduce_tables.py                      # tables -> reproduced/tables.md
    python reproduce_tables.py --figures            # also draws Figures 4-6 -> reproduced/
    python reproduce_tables.py --pack results.zip   # packs the result files needed by this script (no models)

Reads the stored results in results/exp1/, results/ablation/ and results/adapt30/ (included in the repository).
No simulation and no training is run. Unit of analysis: seed (mean over its test days); t-tests with
95% CI on seed means; Holm correction within the families of Table 5. Table E3 of the paper relates paper names to code names.
"""
import argparse
import glob
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["APIN_V2"] = "1"

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from common import adapt30 as A  # noqa: E402

ROOTS = ("results/exp1", "results/ablation", "results/adapt30")
SEEDS = range(1, 11)
ENVS = ("dynamic", "static", "unlimited")
DQNS = {"DDQN": "Double DQN", "Dueling": "Dueling DQN", "PerDQN": "Prioritized replay", "MultiStepDQN": "Multi-step DQN",
        "Rainbow": "Rainbow variant", "DQN": "DQN"}
HEUR = {"Greedy": "Greedy", "LabFirstGreedy": "Lab-first greedy", "BottleneckFirstFO": "Bottleneck-first",
        "ResultsFirstFixedOrder": "Results-first", "FixedOrder": "Fixed order", "Random": "Random"}
PUBLISHED = {"HundoganQL": "Hundogan et al.", "LearningToAct": "Learning to Act", "FORLAPS": "FORLAPS",
             "SolimanDQN": "Soliman et al.", "NextBestAction": "Weinzierl et al."}
VARIANTS = {"full": "Proposed method", "base": "Without replay", "purelog": "Without roster information",
            "changeonly": "Retraining only at staffing changes", "frozen": "Without retraining"}


# ------------------------------------------------------------------ statistics
def one(d):
    """Mean difference, 95% CI and p of a one-sample / paired t-test on seed means."""
    d = np.asarray(d, float)
    m, se = d.mean(), d.std(ddof=1) / len(d) ** .5
    h = stats.t.ppf(.975, len(d) - 1) * se
    return m, m - h, m + h, float(2 * stats.t.sf(abs(m / se), len(d) - 1))


def welch(a, b):
    r = stats.ttest_ind(a, b, equal_var=False)
    c = r.confidence_interval()
    return np.mean(a) - np.mean(b), c.low, c.high, float(r.pvalue)


def holm(ps):
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


# ------------------------------------------------------------------ formatting
def n1(x):
    s = f"{x:.1f}"
    return "0.0" if s == "-0.0" else s


def ms(x, star=False):
    return f"{n1(np.mean(x))} ± {np.std(x, ddof=1):.1f}" + ("*" if star and len(x) == 10 else "")


def ci(r):
    return f"{n1(r[0])} [{n1(r[1])}, {n1(r[2])}]"


def pv(p):
    if p < .001:
        return "<.001"
    if p >= .995:
        return "1"
    return f"{p:.3f}"[1:] if p < .0995 else f"{p:.2f}"[1:]


def table(no, title, head, rows):
    return "\n".join([f"## Table {no}: {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def read(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ RQ1 (fixed staffing)
def rq1_data():
    D = {}
    for e in ENVS:
        d = D[e] = {"dqn": {}, "heur": {h: read(f"results/exp1/{e}/heur/{h}.json") for h in HEUR}, "pub": {}}
        for a in DQNS:
            runs = [read(p) for s in SEEDS if os.path.exists(p := f"results/exp1/{e}/dqn/{a}/s{s}/eval.json")]
            d["dqn"][a] = {t: np.array([r[t]["test"] for r in runs]) for t in ("gen1", "final")}
        for a in PUBLISHED:
            fs = sorted(glob.glob(f"results/exp1/{e}/related/**/progress.json", recursive=True))
            d["pub"][a] = np.array([read(p)["final"]["test_los"] for p in fs if a in p.replace("\\", "/").split("/")])
            assert len(d["pub"][a]) == 5, (e, a, len(d["pub"][a]))
    return D


def table6(D):
    rows = [[HEUR[h]] + [n1(D[e]["heur"][h]["test"]) for e in ENVS] for h in HEUR]
    rows += [[DQNS[a]] + [ms(D[e]["dqn"][a]["final"], True) for e in ENVS] for a in DQNS]
    rows += [[PUBLISHED[a]] + [ms(D[e]["pub"][a]) for e in ENVS] for a in PUBLISHED]
    return table("6", "LoS on 20 test days under fixed staffing (five seeds, *: ten seeds)",
                 ["Method", "Dynamic", "Static", "Unlimited"], rows)


def table7(D):
    col = {}
    for e in ENVS:
        x, H = D[e]["dqn"]["DDQN"]["final"], D[e]["heur"]
        best = min((h for h in HEUR if h != "Random"), key=lambda h: H[h]["val"])       # selected on validation days
        R = [one(x - H[best]["test"])] + [welch(x, D[e]["pub"][a]) for a in PUBLISHED]
        col[e] = [(ci(r), pv(q)) for r, q in zip(R, holm([r[3] for r in R]))]
    rows = [[k] + [c for e in ENVS for c in col[e][i]] for i, k in enumerate(["Best heuristic", *PUBLISHED.values()])]
    return table("7", "Double DQN minus the compared method [95% CI], Holm-adjusted p",
                 ["Compared with"] + [x for e in ENVS for x in (e.capitalize(), "p")], rows)


def table8():
    R = {a: [read(f"results/ablation/dynamic/{a}/DDQN/s{s}/result.json") for s in SEEDS] for a in ("iterative", "fixed", "fresh_random")}
    v = {a: np.array([r["final"]["test"] for r in x]) for a, x in R.items()}
    T = [one(v["iterative"] - v[a]) for a in ("fixed", "fresh_random")]
    q = holm([t[3] for t in T])
    return table("8", "Controls for repeated retraining (dynamic, ten seeds)", ["Training", "LoS", "Repeated retraining minus this", "p"],
                 [["After round 1", ms([r["gen1"]["test"] for r in R["iterative"]]), "--", "--"],
                  ["Fixed log, 8 rounds", ms(v["fixed"]), ci(T[0]), pv(q[0])],
                  ["New logs of Random, 8 rounds", ms(v["fresh_random"]), ci(T[1]), pv(q[1])],
                  ["Repeated retraining, 8 rounds", ms(v["iterative"]), "--", "--"]])


def table_f1(D):
    rows = []
    for e in ENVS:
        R = {a: one(D[e]["dqn"][a]["final"] - D[e]["dqn"][a]["gen1"]) for a in DQNS}
        q = dict(zip(R, holm([r[3] for r in R.values()])))
        for a in ("DQN", "DDQN", "Dueling", "PerDQN", "MultiStepDQN", "Rainbow"):
            g = D[e]["dqn"][a]
            rows.append([f"{e.capitalize()} ({n1(D[e]['heur']['Random']['test'])})", DQNS[a] + ("*" if len(g["final"]) == 10 else ""),
                         n1(g["gen1"].mean()), n1(g["final"].mean()), ci(R[a]), pv(q[a])])
    return table("F1", "LoS after the first and the last training round", ["Mechanism (Random)", "Variant", "Round 1", "Round 8", "Difference [95% CI]", "p"], rows)


# ------------------------------------------------------------------ RQ2-RQ4 (changing staffing)
def cell(env, scen, T, variants=("full", "base")):
    """{method: array seed x 30 days of LoS}, configurations per day, mask of the first two days after a change."""
    V = A.val_table(env, A.OUT_ROOT, cfgs=A.all_configs() + (A.CFG_C if scen == "C" else []))
    cfg = [A.cfg_of(d, T, scen) for d in range(A.DAYS + 1)]
    out, fixed = {}, A.portfolio(A.val_table(env, A.OUT_ROOT), 1)[0]                   # best fixed heuristic on D0-D5
    for s in SEEDS:
        M = read(A.heur_path(env, s, A.OUT_ROOT, scen))
        S = A.strategies(M, V, T, scen)
        row = {h: [M[cfg[d]][h][d] for d in range(1, A.DAYS + 1)] for h in ("Greedy", "BottleneckFirstFO")}
        row |= {"Oracle": S["Oracle"], "ETC": S["ETC bandit"], "UCB": S["UCB bandit"], "Rule": S["R2"]}
        row["Best fixed heuristic"] = row[fixed]
        for v in variants:
            h = read(os.path.join(A.rl_dir(env, scen, T, v, s, A.OUT_ROOT, "DDQN"), "history.json"))
            assert [x["cfg"] for x in h] == cfg, (env, scen, T, v, s)
            row[v] = [x["los"] for x in h[1:]]
        for k, x in row.items():
            out.setdefault(k, []).append(x)
    ch = [False] + [cfg[d] != cfg[d - 1] for d in range(1, A.DAYS + 1)]
    after = np.array([ch[d] or (d >= 2 and ch[d - 1]) for d in range(1, A.DAYS + 1)])
    return {k: np.array(x, float) for k, x in out.items()}, cfg[1:], after, fixed


def regret(D, k, mask=slice(None)):
    return (D[k] - D["Oracle"])[:, mask].mean(1)


def family(D, refs):
    R = {k: one((D["full"] - D[k]).mean(1)) for k in refs}
    return R, dict(zip(R, holm([r[3] for r in R.values()])))


def table9(C):
    rows = []
    for k, n in (("Greedy", "Greedy"), ("BottleneckFirstFO", "Bottleneck-first"), ("ETC", "ETC"), ("UCB", "UCB"), ("base", "Without replay"), ("full", "Proposed method")):
        rows.append([n] + [ms(regret(C[T][0], k)) for T in (3, 6, 15)] + [ms(regret(C[T][0], k, C[T][2])) for T in (3, 6, 15)])
    rows.append(["Oracle: LoS"] + [n1(C[T][0]["Oracle"].mean()) for T in (3, 6, 15)] + [""] * 3)
    return table("9", "Regret over 30 days and on the first two days after a change (changes every 3, 6, 15 days)",
                 ["Change every", "3 days", "6 days", "15 days", "3 days (first two)", "6 days (first two)", "15 days (first two)"], rows)


REFS = {"base": "Without replay", "Best fixed heuristic": "Best fixed heuristic", "Greedy": "Greedy", "UCB": "UCB", "Oracle": "Oracle"}


def table10(C):
    F = {T: family(C[T][0], REFS) for T in (3, 6, 15)}
    assert all(C[T][3] == "BottleneckFirstFO" for T in F)
    return table("10", "Proposed method minus the compared method over 30 days", ["Compared with", "Every 3 days", "p", "Every 6 days", "p", "Every 15 days", "p"],
                 [["Bottleneck-first" if k == "Best fixed heuristic" else n] + [x for T in F for x in (ci(F[T][0][k]), pv(F[T][1][k]))] for k, n in REFS.items()])


def table11(C):
    F = {T: family(C[T][0], [v for v in VARIANTS if v != "full"]) for T in (6, 15)}
    rows = []
    for v, n in VARIANTS.items():
        r = ["Without counterfactual replay" if v == "base" else n]
        for T in F:
            r += [ms(regret(C[T][0], v))] + (["--", "--"] if v == "full" else [ci(F[T][0][v]), pv(F[T][1][v])])
        rows.append(r)
    return table("11", "Regret over 30 days without single components", ["Variant", "6 days: regret", "Diff.", "p", "15 days: regret", "Diff.", "p"], rows)


def table12_f2(L):
    F = {}
    for k, (D, _, _, fixed) in L.items():
        F[k] = family(D, [r for r in REFS if not (r == "Greedy" and fixed == "Greedy")])
    rows, rf = [["Proposed method"] + [x for k in L for x in (ms(regret(L[k][0], "full")), "--", "--")]], []
    for r, n in REFS.items():
        a, b = [n], [n]
        for k in L:
            if r not in F[k][0]:
                a += ["(best fixed heuristic)", "", ""]
                b += ["(best fixed heuristic)"]
                continue
            t, q = F[k][0][r], F[k][1][r]
            a += ["0" if r == "Oracle" else ms(regret(L[k][0], r)), n1(t[0]), pv(q)]
            b += [ci(t)]
        rows.append(a)
        rf.append(b)
    return (table("12", "Generalization to new conditions: regret over 30 days, changes every 6 days", ["Method"] + [x for k in L for x in (f"{k}: regret", "Diff.", "p")], rows),
            table("F2", "Proposed method minus the compared method with 95% CI", ["Compared with", *L], rf))


def table_f3(X):
    rows = []
    for k, c in X.items():
        t = one((c[0]["full"] - c[0]["Rule"]).mean(1))
        rows.append([k, ms(regret(c[0], "Rule")), ms(regret(c[0], "full")), ci(t), pv(t[3])])
    return table("F3", "Expert rule and proposed method (unadjusted p)", ["Experiment", "Rule", "Proposed method", "Proposed minus rule [95% CI]", "p"], rows)


PAPER_CFG = dict(zip(["base", "Bmid", "B2_strong", "B3p", "B4_gus", "B5_multi"], [f"D{i}" for i in range(6)])) \
    | dict(zip(["N1_endo", "N2_endo_xray", "N3_exam", "N4_lab", "N5_mild"] + A.CFG_C, [f"H{i}" for i in range(1, 11)]))


def patients(env, scen, T):
    """Patients per day (seed x 30 days), read from the runs of the proposed method."""
    return np.array([[x["N"] for x in read(os.path.join(A.rl_dir(env, scen, T, "full", s, A.OUT_ROOT, "DDQN"), "history.json"))[1:]]
                     for s in SEEDS], float)


def table_f4(cols):
    """Exploratory analysis by day and configuration. cols: {label: (cell(...), patients)}."""
    rows = {k: [] for k in ("Days with lower LoS than Bottleneck-first (%)", "Days with lower LoS than Greedy (%)",
                            "Configurations with negative regret", "Worst configuration: proposed method",
                            "Worst configuration: Bottleneck-first", "Worst configuration: Greedy",
                            "Worst configuration: UCB", "Worst configuration: ETC",
                            "Patient hours per day saved against Bottleneck-first")}
    for (D, cfg, _, _), N in cols.values():
        f, cf = D["full"], np.array(cfg)
        worst = lambda k: max((D[k] - D["Oracle"])[:, cf == c].mean() for c in set(cfg))
        neg = [PAPER_CFG[c] for c in sorted(set(cfg), key=lambda c: int(PAPER_CFG[c][1:]))
               if (f - D["Oracle"])[:, cf == c].mean() < 0]
        v = [f"{100 * (f < D['Best fixed heuristic']).mean():.0f}", f"{100 * (f < D['Greedy']).mean():.0f}",
             f"{', '.join(neg)} ({len(neg)} of {len(set(cfg))})", n1(worst("full")), n1(worst("Best fixed heuristic")),
             n1(worst("Greedy")), n1(worst("UCB")), n1(worst("ETC")),
             n1(((D["Best fixed heuristic"] - f) * N).sum(1).mean() / 60 / f.shape[1])]
        for k, x in zip(rows, v):
            rows[k].append(x)
    return table("F4", "Analysis by day and configuration (exploratory; dynamic mechanism, ten seeds)",
                 ["", *cols], [[k, *x] for k, x in rows.items()])


# ------------------------------------------------------------------ figures
def figures(C, H, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, green, grey = "#2a6fb0", "#c8611a", "#1b8a6b", "#5b6770"
    t9 = stats.t.ppf(.975, 9) / 10 ** .5

    f, ax = plt.subplots(figsize=(4.7, 2.7))
    for arm, lab, c, st in (("fixed", "Fixed log", grey, "s--"), ("fresh_random", "New logs of Random", orange, "^-."), ("iterative", "Repeated retraining", blue, "o-")):
        Y = np.array([[g["val"] for g in read(f"results/ablation/dynamic/{arm}/DDQN/s{s}/result.json")["history"]] for s in SEEDS])
        m, e, x = Y.mean(0), t9 * Y.std(0, ddof=1), np.arange(1, 9)
        ax.fill_between(x, m - e, m + e, color=c, alpha=.13, lw=0)
        ax.plot(x, m, st, color=c, ms=4, label=lab)
    for h in ("Random", "Greedy"):
        ax.axhline(read(f"results/exp1/dynamic/heur/{h}.json")["val"], color="k", lw=.9, ls={"Random": ":", "Greedy": "--"}[h], label=h)
    ax.set(xlabel="Round (1,500 episodes each)", ylabel="LoS on validation days (minutes)")
    ax.legend(fontsize=7)
    f.savefig(os.path.join(out, "figure4_learning_curves.pdf"), bbox_inches="tight")

    f, ax = plt.subplots(figsize=(5.3, 2.6))
    for k, lab, c, st in (("BottleneckFirstFO", "Bottleneck-first", green, "^-."), ("base", "Without counterfactual replay", orange, "s--"), ("full", "Proposed method", blue, "o-")):
        ax.plot(np.arange(1, 31), (C[6][0][k] - C[6][0]["Oracle"]).mean(0), st, color=c, ms=3, label=lab)
    for d in (6, 12, 18, 24):
        ax.axvline(d + .5, color="grey", lw=.8, ls=":")
    ax.axhline(0, color="k", lw=.9)
    ax.set(xlabel="Day", ylabel="Regret (minutes)")
    ax.legend(fontsize=7)
    f.savefig(os.path.join(out, "figure5_daily_regret.pdf"), bbox_inches="tight")

    f, axs = plt.subplots(1, 3, figsize=(6.2, 2.7), sharey=True, gridspec_kw={"width_ratios": [6, 5, 5]})
    names = (["base", "Bmid", "B2_strong", "B3p", "B4_gus", "B5_multi"], ["N1_endo", "N2_endo_xray", "N3_exam", "N4_lab", "N5_mild"], A.CFG_C)
    for ax, (D, cfg, _, _), cs, lab in zip(axs, (C[3], H["H1-H5"], H["H6-H10"]), names, ("D{0}", "H{1}", "H{6}")):
        cfg, o = np.array(cfg), int(lab[2:-1])
        for j, (k, n, c, mk) in enumerate((("full", "Proposed method", blue, "o"), ("BottleneckFirstFO", "Bottleneck-first", green, "^"), ("Greedy", "Greedy", orange, "s"))):
            Y = [regret(D, k, cfg == g) for g in cs]
            ax.errorbar(np.arange(len(cs)) + (j - 1) * .22, [y.mean() for y in Y], [t9 * y.std(ddof=1) for y in Y], fmt=mk, color=c, ms=4, label=n)
        ax.axhline(0, color="k", lw=.9)
        ax.set_xticks(range(len(cs)), [f"{lab[0]}{i + o}" for i in range(len(cs))])
    axs[0].set_ylabel("Regret (minutes)")
    f.legend(*axs[0].get_legend_handles_labels(), fontsize=7, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.02))
    f.savefig(os.path.join(out, "figure6_regret_per_configuration.pdf"), bbox_inches="tight")


def pack(dst):
    n = 0
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for r in ROOTS:
            for p in sorted(glob.glob(f"{r}/**/*.json", recursive=True)):
                z.write(p, p.replace("\\", "/"))
                n += 1
    print(f"{dst}: {n} files, {os.path.getsize(dst) / 1e6:.1f} MB")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="reproduced")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--pack", metavar="ZIP")
    a = ap.parse_args(argv)
    miss = [r for r in ROOTS if not os.path.isdir(r)]
    if miss:
        sys.exit(f"Missing {miss}: unpack the results archive of the release in the repository root.")
    if a.pack:
        return pack(a.pack)
    D = rq1_data()
    C = {T: cell("dynamic", "A", T, ("full", "base") if T == 3 else tuple(VARIANTS)) for T in (3, 6, 15)}
    L = {"H1-H5": cell("dynamic", "B", 6), "H6-H10": cell("dynamic", "C", 6), "Static": cell("static", "A", 6), "Unlimited": cell("unlimited", "A", 6)}
    t12, f2 = table12_f2(L)
    X = {f"D0-D5, every {T} days": C[T] for T in C} | {f"{k}, every 6 days": c for k, c in L.items()}
    txt = "# Result tables of the revised paper\n\n" + "\n".join(
        [table6(D), table7(D), table8(), table9(C), table10(C), table11(C), t12, table_f1(D), f2, table_f3(X),
         table_f4({f"Every {T} days": (C[T], patients("dynamic", "A", T)) for T in C} | {"H6-H10": (L["H6-H10"], patients("dynamic", "C", 6))})])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "tables.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    if a.figures:
        figures(C, L, a.out)
    print(txt)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
