"""Demo and calibration on the simulated denial-extraction task.

``run()``: a baseline and five candidate changes, each with the verdict a
careful reviewer would want, plus the trace summary.

``calibrate()``: the gate's own error rates. Many comparisons where nothing
changed (how often does it block anyway?) and many with a known regression
(how often does it catch it?).
"""
from __future__ import annotations

from dataclasses import replace

from . import gate
from .prompts import Prompt
from .simulate import PROFILES, SYSTEM, Simulated, make_suite
from .suite import parse, run as run_suite
from .trace import Tracer

PROMPT = Prompt("denial_extract", SYSTEM, "Denial note:\n{note}", "1")
SCENARIOS = [
    ("reworded prompt, same model", "reworded-prompt", "pass"),
    ("switch to a smaller, faster model", "small-model", "block"),
    ("prompt edit drops the JSON instruction", "no-json-instruction", "block"),
    ("verbose model: same answers, 3x the tokens", "verbose-model", "warn"),
    ("model that sometimes echoes the patient's name", "leaky", "block"),
]


def suite(n: int = 40, repeats: int = 5):
    return parse(make_suite(n, repeats=repeats), base_dir=None, prompt=PROMPT)


def run(verbose: bool = True, tracer: Tracer | None = None) -> dict:
    tracer = tracer or Tracer()
    s = suite()
    base = run_suite(s, Simulated(PROFILES["baseline"]), tracer)
    rows = []
    for title, profile, expected in SCENARIOS:
        cand = run_suite(s, Simulated(PROFILES[profile]), tracer)
        g = gate.compare(base, cand)
        rows.append({"change": title, "expected": expected, "got": g["verdict"], "ok": g["verdict"] == expected,
                     "findings": g["findings"], "pass_rate": cand["summary"]["pass_rate"]})
        if verbose:
            print(f"{'ok  ' if g['verdict'] == expected else 'MISS'} [{g['verdict']:<5}] {title}  "
                  f"(pass rate {base['summary']['pass_rate']:.1%} → {cand['summary']['pass_rate']:.1%})")
            for lvl, msg in g["findings"]:
                print(f"         {lvl}: {msg}")
    if verbose:
        print("\ntraces (per model/prompt):")
        for r in tracer.summary():
            print(f"  {r['model']:<12} calls {r['calls']:>4}  p50 {r['p50_ms']:>7.1f} ms  p95 {r['p95_ms']:>7.1f} ms  "
                  f"tokens out {r['tokens_out']:>6}  {r['tokens_out_per_s']} tok/s")
    return {"scenarios": len(rows), "correct": sum(r["ok"] for r in rows), "results": rows,
            "baseline_pass_rate": base["summary"]["pass_rate"]}


def calibrate(trials: int = 200, n: int = 40, repeats: int = 5, effects=(1.5, 2.0, 3.0), verbose: bool = True) -> dict:
    s = suite(n, repeats)
    P = PROFILES["baseline"]

    def one(profile, seed):
        return run_suite(s, Simulated(replace(profile, seed=seed)), Tracer())

    def verdicts(cand_profile, trials, offset):
        blocks = warns = 0
        drops = []
        for t in range(trials):
            b = one(P, 10_000 + offset + 2 * t)
            c = one(cand_profile, 10_001 + offset + 2 * t)
            g = gate.compare(b, c, n_perm=2000)
            quality = [lvl for lvl, msg in g["findings"] if "quality" in msg]
            blocks += "block" in quality
            warns += "warn" in quality
            drops.append(g["mean_diff"])
        return blocks / trials, warns / trials, sum(drops) / len(drops)

    out = {"trials": trials, "cases": n, "repeats": repeats}
    fb, fw, _ = verdicts(P, trials, 0)
    out["no_change"] = {"false_block_rate": fb, "inconclusive_warn_rate": fw}
    if verbose:
        print(f"no change, {trials} trials: blocked {fb:.1%}, inconclusive warning {fw:.1%}")
    out["regressions"] = []
    for k in effects:
        worse = replace(P, model="sim-worse", skill_error=P.skill_error * k, amount_error=P.amount_error * k)
        br, wr, drop = verdicts(worse, max(50, trials // 4), 1_000_000 * int(k * 10))
        out["regressions"].append({"error_multiplier": k, "mean_drop": round(drop, 4), "caught": br, "warned": wr})
        if verbose:
            print(f"errors x{k}: true drop {drop:+.1%}, blocked {br:.0%}, warned {wr:.0%}")
    return out
