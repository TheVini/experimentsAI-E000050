"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Metric: test nRMSE against the CLEAN target (geometric means and Welch tests on log nRMSE); a diverged run is scored 10.0 (as in E000026-r2) and counted.
Cells: 4 formulas x 2 advantage arms A in {wav, logmul}; baseline = the plain MLP. R_A(s) = geometric-mean nRMSE of A / that of the MLP at label-noise level s (<1: A better).
Confirmatory (Holm over the 8 cells): interaction delta = [ln nRMSE_A(1.0) - ln nRMSE_mlp(1.0)] - [ln nRMSE_A(0) - ln nRMSE_mlp(0)] > ln 1.25, i.e. R_A(1.0)/R_A(0) > 1.25: the advantage over the MLP
shrinks by more than 25% between the clean data and noise 1.0; one-sided Welch-Satterthwaite test of the weighted sum of four independent group means (10 seeds each), H0: delta <= ln 1.25.
H1 = the interaction is shown (Holm) in at least 6 of the 8 cells. Reported with it: R_A(0), R_A(0.3), R_A(1.0) with 95% CIs (Welch on log nRMSE, two-sided), and whether A is still better than the MLP at noise 1.0.
Exploratory (uncorrected): the same interaction with the augmented MLP (mlp_aug) as baseline (is the shrinkage only regularisation?), mlp_aug against mlp, divergences."""
import json, math
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SP = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
TASKS, NOISE = SP["tasks"], SP["noise"]
ADV = ["wav", "logmul"]
THR = math.log(1.25)


def key(task, noise, arm):
    return f"{task}_n{str(noise).replace('.', 'p')}_{arm}"


def lg(task, noise, arm):
    return np.log(np.array([json.loads(p.read_text(encoding="utf-8"))["test_nrmse"] for p in sorted((RES / "final").glob(f"{key(task, noise, arm)}_seed*.json"))], dtype=float))


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def combo(groups, weights, shift=0.0):
    est = sum(w * g.mean() for g, w in zip(groups, weights))
    v = [w * w * g.var(ddof=1) / len(g) for g, w in zip(groups, weights)]
    se = math.sqrt(sum(v)); df = sum(v) ** 2 / sum(x * x / (len(g) - 1) for x, g in zip(v, groups)); t95 = stats.t.ppf(0.975, df)
    return {"est": float(est), "ci95": [float(est - t95 * se), float(est + t95 * se)], "df": float(df), "p_greater": float(stats.t.sf((est - shift) / se, df)), "p_two": float(2 * stats.t.sf(abs(est / se), df))}


def ratio(task, noise, a, base):
    c = combo([lg(task, noise, a), lg(task, noise, base)], [1, -1])
    return c, math.exp(c["est"]), [math.exp(c["ci95"][0]), math.exp(c["ci95"][1])]


def main():
    out = {"cells": {}, "means": {}}
    L = ["Geometric-mean test nRMSE against the clean target (10 seeds)", "", "| Formula | Noise | mlp | mlp_aug | wav | logmul |", "|---|---|---|---|---|---|"]
    for t in TASKS:
        for n in NOISE:
            row = [math.exp(lg(t, n, a).mean()) for a in ("mlp", "mlp_aug", "wav", "logmul")]
            L.append(f"| {t} | {n} | " + " | ".join(f"{x:.4f}" for x in row) + " |")
            out["means"][f"{t}_{n}"] = dict(zip(("mlp", "mlp_aug", "wav", "logmul"), row))
    cells, ps = [], []
    for t in TASKS:
        for a in ADV:
            d = combo([lg(t, 1.0, a), lg(t, 1.0, "mlp"), lg(t, 0.0, a), lg(t, 0.0, "mlp")], [1, -1, -1, 1], THR)
            cells.append((t, a, d)); ps.append(d["p_greater"])
    adj = holm(ps)
    L += ["", "Confirmatory: does the advantage of A over the MLP shrink by more than 25% from noise 0 to noise 1.0 (Holm over 8 cells)", "",
          "| Formula | A | R(0) | R(0.3) | R(1.0) [95% CI] | R(1.0)/R(0) [95% CI] | p (raw) | p (Holm) | shrinks > 25%? | A still better at 1.0? |", "|---|---|---|---|---|---|---|---|---|---|"]
    ok = 0
    for (t, a, d), ph in zip(cells, adj):
        r0, r3, r1 = ratio(t, 0.0, a, "mlp"), ratio(t, 0.3, a, "mlp"), ratio(t, 1.0, a, "mlp")
        shrink = bool(ph < 0.05); ok += shrink
        better = r1[2][1] < 1.0
        out["cells"][f"{t}_{a}"] = {"R0": r0[1], "R03": r3[1], "R1": r1[1], "R1_ci": r1[2], "interaction_ratio": math.exp(d["est"]), "interaction_ci": [math.exp(d["ci95"][0]), math.exp(d["ci95"][1])],
                                    "p_raw": d["p_greater"], "p_holm": float(ph), "shrinks": shrink, "still_better_at_1": bool(better)}
        L.append(f"| {t} | {a} | {r0[1]:.2f} | {r3[1]:.2f} | {r1[1]:.2f} [{r1[2][0]:.2f}, {r1[2][1]:.2f}] | {math.exp(d['est']):.2f} [{math.exp(d['ci95'][0]):.2f}, {math.exp(d['ci95'][1]):.2f}] | {d['p_greater']:.4g} | {ph:.4g} | {'yes' if shrink else 'no'} | {'yes' if better else 'no'} |")
    h1 = ok >= 6
    out["n_shrink"] = ok; out["h1"] = bool(h1)
    L += ["", f"Cells with a shown shrinkage of more than 25%: {ok} of 8. H1 (at least 6 of 8): " + ("**supported**" if h1 else "**not supported**"), "",
          "Exploratory (uncorrected): R_A(1.0) with the augmented MLP as baseline, and mlp_aug against mlp", "", "| Formula | wav / mlp_aug at 1.0 | logmul / mlp_aug at 1.0 | mlp_aug / mlp at 0 | mlp_aug / mlp at 1.0 |", "|---|---|---|---|---|"]
    for t in TASKS:
        a1, a2 = ratio(t, 1.0, "wav", "mlp_aug"), ratio(t, 1.0, "logmul", "mlp_aug")
        b0, b1 = ratio(t, 0.0, "mlp_aug", "mlp"), ratio(t, 1.0, "mlp_aug", "mlp")
        L.append(f"| {t} | {a1[1]:.2f} [{a1[2][0]:.2f}, {a1[2][1]:.2f}] | {a2[1]:.2f} [{a2[2][0]:.2f}, {a2[2][1]:.2f}] | {b0[1]:.2f} [{b0[2][0]:.2f}, {b0[2][1]:.2f}] | {b1[1]:.2f} [{b1[2][0]:.2f}, {b1[2][1]:.2f}] |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
