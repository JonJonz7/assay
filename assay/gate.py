"""The gate: is the candidate (new prompt, model or parameters) worse than the baseline?

"Score went from 0.82 to 0.80" is noise as often as it is signal. LLM outputs
vary run to run, so a gate that compares two averages either blocks good
changes (flaky CI that people learn to ignore) or lets real regressions
through. This gate decides like an experiment:

1. **Paired by case.** Each case's pass rate in the candidate is compared with
   the same case in the baseline (d_i = p_cand - p_base). Pairing removes the
   case-difficulty variance that dominates eval scores.
2. **Sign-flip permutation test** on the mean of d_i. Under "no change" each
   d_i is as likely to be +x as -x, so randomly flipping signs gives the null
   distribution exactly, with no normality assumption. One-sided p-value.
3. **Effect size.** A regression must be both significant (p < alpha) *and* at
   least ``min_effect`` (default 3 points): a statistically real 0.4-point drop
   is not worth blocking a merge.
4. **Inconclusive is its own answer.** A drop of at least twice ``min_effect``
   that isn't significant means "not enough evidence": warn, and say how to get
   it (more repeats or cases), instead of guessing either way. (At 1x the
   warning fired on 17.5% of no-change comparisons in calibration, too often
   to be trusted; at 2x it is rare. See docs/DESIGN.md.)
5. **Hard constraints aren't statistics.** Any new failure of a ``critical``
   check (PHI echoed, a fabricated code) blocks, whatever the p-value.
6. **Cost and speed.** p95 latency, output tokens and cost rising by more than
   ``slowdown`` (25%) is a warning: same answers, bigger bill.
"""
from __future__ import annotations

import itertools
import random

MARKER = "<!-- assay-gate -->"


def sign_flip_p(d: list[float], n_perm: int = 20000, seed: int = 7) -> float:
    """One-sided p-value for mean(d) being this low by chance (paired sign-flip test)."""
    nz = [x for x in d if x != 0]
    if not nz:
        return 1.0
    obs = sum(d) / len(d)
    n = len(d)
    if len(nz) <= 16:  # exact
        hits = total = 0
        for signs in itertools.product((1, -1), repeat=len(nz)):
            total += 1
            hits += sum(s * x for s, x in zip(signs, nz)) / n <= obs + 1e-12
        return hits / total
    rng = random.Random(seed)
    hits = sum(sum(x if rng.random() < 0.5 else -x for x in nz) / n <= obs + 1e-12 for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def bootstrap_ci(d: list[float], n_boot: int = 5000, seed: int = 11, level: float = 0.95) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int((1 - level) / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 + level) / 2 * n_boot))]
    return lo, hi


def _rel(a: float, b: float) -> float | None:
    return None if not a else (b - a) / a


def compare(base: dict, cand: dict, alpha: float = 0.05, min_effect: float = 0.03,
            slowdown: float = 0.25, n_perm: int = 20000) -> dict:
    common = sorted(set(base["cases"]) & set(cand["cases"]))
    if not common:
        raise ValueError("baseline and candidate share no case ids")
    d = [cand["cases"][c]["pass_rate"] - base["cases"][c]["pass_rate"] for c in common]
    mean_d = sum(d) / len(d)
    p_worse = sign_flip_p(d, n_perm)
    p_better = sign_flip_p([-x for x in d], n_perm)
    lo, hi = bootstrap_ci(d)
    bs, cs = base["summary"], cand["summary"]

    findings = []  # (level, message)
    if mean_d <= -min_effect and p_worse < alpha:
        findings.append(("block", f"quality drops {mean_d:+.1%} (95% CI {lo:+.1%} to {hi:+.1%}, p = {p_worse:.3f})"))
    elif mean_d <= -2 * min_effect:
        findings.append(("warn", f"quality may drop {mean_d:+.1%} but the evidence is weak (p = {p_worse:.2f}); "
                                 f"add repeats or cases to decide"))
    elif mean_d >= min_effect and p_better < alpha:
        findings.append(("info", f"quality improves {mean_d:+.1%} (95% CI {lo:+.1%} to {hi:+.1%}, p = {p_better:.3f})"))

    base_crit = {c for c in common if any(r["critical_failed"] for r in base["cases"][c]["runs"])}
    new_crit = []
    for c in common:
        if c in base_crit:
            continue
        hits = [f for r in cand["cases"][c]["runs"] for f in r["critical_failed"]]
        if hits:
            new_crit.append((c, sorted(set(hits)), len(hits), len(cand["cases"][c]["runs"])))
    if new_crit:
        n = sum(x[2] for x in new_crit)
        ex = ", ".join(f"{c} ({'/'.join(h)})" for c, h, _, _ in new_crit[:3])
        findings.append(("block", f"{n} new critical failure(s) in {len(new_crit)} case(s): {ex}"))

    for key, what in (("p95_ms", "p95 latency"), ("tokens_out_mean", "output tokens per call"), ("cost_usd", "cost")):
        r = _rel(bs[key], cs[key])
        if r is not None and r > slowdown:
            findings.append(("warn", f"{what} up {r:+.0%} ({bs[key]:,} → {cs[key]:,})"))
    if cs["errors"] > bs["errors"]:
        findings.append(("warn", f"call errors {bs['errors']} → {cs['errors']}"))

    per_case = sorted(({"case": c, "base": base["cases"][c]["pass_rate"], "cand": cand["cases"][c]["pass_rate"]}
                       for c in common), key=lambda x: x["cand"] - x["base"])
    flaky_new = [c for c in common if 0 < cand["cases"][c]["pass_rate"] < 1 and base["cases"][c]["pass_rate"] in (0, 1)]
    levels = {f[0] for f in findings}
    verdict = "block" if "block" in levels else "warn" if "warn" in levels else "pass"
    return {
        "verdict": verdict, "findings": findings, "cases_compared": len(common),
        "only_in_base": sorted(set(base["cases"]) - set(cand["cases"])),
        "only_in_candidate": sorted(set(cand["cases"]) - set(base["cases"])),
        "mean_diff": round(mean_d, 4), "ci95": [round(lo, 4), round(hi, 4)],
        "p_worse": round(p_worse, 4), "p_better": round(p_better, 4),
        "base": {k: base[k] for k in ("prompt_id", "prompt_hash", "model", "repeats")} | {"summary": bs},
        "candidate": {k: cand[k] for k in ("prompt_id", "prompt_hash", "model", "repeats")} | {"summary": cs},
        "worst_cases": [x for x in per_case if x["cand"] < x["base"]][:10],
        "newly_flaky": flaky_new,
        "settings": {"alpha": alpha, "min_effect": min_effect, "slowdown": slowdown},
    }


def markdown(g: dict) -> str:
    icon = {"pass": "PASS", "warn": "REVIEW", "block": "BLOCK"}[g["verdict"]]
    b, c = g["base"], g["candidate"]
    bs, cs = b["summary"], c["summary"]
    lines = [MARKER, f"### LLM eval gate: {icon}", "",
             f"`{c['prompt_id']}@{c['prompt_hash']}` on `{c['model']}` vs baseline "
             f"`{b['prompt_id']}@{b['prompt_hash']}` on `{b['model']}`: {g['cases_compared']} cases × "
             f"{c['repeats']} samples, paired.", ""]
    lines += [f"- **{lvl}**: {msg}" for lvl, msg in g["findings"]] or ["- No regression found."]
    lines += ["", "| | Baseline | Candidate |", "|---|---|---|",
              f"| Pass rate | {bs['pass_rate']:.1%} | {cs['pass_rate']:.1%} |",
              f"| Critical failures | {bs['critical_failures']} | {cs['critical_failures']} |",
              f"| p50 / p95 latency (ms) | {bs['p50_ms']:,} / {bs['p95_ms']:,} | {cs['p50_ms']:,} / {cs['p95_ms']:,} |",
              f"| Output tokens per call | {bs['tokens_out_mean']} | {cs['tokens_out_mean']} |",
              f"| Cost | ${bs['cost_usd']:.4f} | ${cs['cost_usd']:.4f} |",
              f"| Errors | {bs['errors']} | {cs['errors']} |", "",
              f"Mean paired difference {g['mean_diff']:+.1%}, 95% CI {g['ci95'][0]:+.1%} to {g['ci95'][1]:+.1%}, "
              f"one-sided p = {g['p_worse']:.3f}."]
    if g["worst_cases"]:
        lines += ["", "<details><summary>Cases that got worse</summary>", "", "| Case | Baseline | Candidate |",
                  "|---|---|---|"]
        lines += [f"| {x['case']} | {x['base']:.0%} | {x['cand']:.0%} |" for x in g["worst_cases"]] + ["", "</details>"]
    if cs["check_failures"]:
        top = ", ".join(f"{k} ×{v}" for k, v in list(cs["check_failures"].items())[:5])
        lines += ["", f"Most-failed checks (candidate): {top}."]
    return "\n".join(lines)
