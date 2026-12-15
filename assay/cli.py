"""assay run | gate | traces | demo | make-suite"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import gate as gate_mod
from .providers import from_spec
from .trace import Tracer


def cmd_run(a) -> int:
    from . import suite as suite_mod
    from .prompts import load as load_prompt
    s = suite_mod.load(a.suite, load_prompt(a.prompt) if a.prompt else None)
    provider = from_spec(a.provider, a.base_url)
    prices = json.loads(Path(a.prices).read_text()) if a.prices else None
    tracer = Tracer(a.traces or ":memory:", store_content=not a.no_content, prices=prices)
    res = suite_mod.run(s, provider, tracer, workers=a.workers, repeats=a.repeats)
    sm = res["summary"]
    print(f"{res['suite']}: {res['prompt_id']}@{res['prompt_hash']} on {res['model']}  "
          f"pass {sm['pass_rate']:.1%}  critical {sm['critical_failures']}  errors {sm['errors']}  "
          f"p95 {sm['p95_ms']:,} ms  {res['duration_s']} s", file=sys.stderr)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    else:
        print(json.dumps(res["summary"], indent=2))
    if a.pulse:
        from .pulse_export import send
        print(f"pulse: {send(tracer, a.pulse, os.environ.get(a.pulse_key_env, ''))}", file=sys.stderr)
    return 0


def cmd_gate(a) -> int:
    base = json.loads(Path(a.baseline).read_text())
    cand = json.loads(Path(a.candidate).read_text())
    g = gate_mod.compare(base, cand, alpha=a.alpha, min_effect=a.min_effect, slowdown=a.slowdown)
    md = gate_mod.markdown(g)
    if a.format == "md":
        print(md)
    elif a.format == "json":
        print(json.dumps(g, indent=2))
    else:
        print(f"gate: {g['verdict'].upper()}  (mean paired diff {g['mean_diff']:+.1%}, p = {g['p_worse']:.3f})")
        for lvl, msg in g["findings"]:
            print(f"  {lvl:<5} {msg}")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md + "\n")
    if a.comment:
        from . import github
        repo, number = github.pr_from_env()
        action, cid = github.upsert_comment(md, repo, number, os.environ.get("GITHUB_TOKEN", ""))
        print(f"PR comment {action} ({cid})", file=sys.stderr)
    return 1 if g["verdict"] == "block" or (a.fail_on_warn and g["verdict"] == "warn") else 0


def cmd_traces(a) -> int:
    t = Tracer(a.db)
    rows = t.summary()
    if a.format == "json":
        print(json.dumps(rows, indent=2))
        return 0
    print(f"{'model':<20} {'prompt':<18} {'calls':>6} {'err':>4} {'p50 ms':>8} {'p95 ms':>8} {'tok in':>8} "
          f"{'tok out':>8} {'tok/s':>6} {'cost $':>9}")
    for r in rows:
        print(f"{str(r['model'])[:20]:<20} {str(r['prompt_id'])[:18]:<18} {r['calls']:>6} {r['errors']:>4} "
              f"{r['p50_ms']:>8.0f} {r['p95_ms']:>8.0f} {r['tokens_in']:>8} {r['tokens_out']:>8} "
              f"{r['tokens_out_per_s'] or 0:>6} {r['cost_usd']:>9.4f}")
    return 0


def cmd_demo(a) -> int:
    from . import demo
    if a.calibrate:
        print(json.dumps(demo.calibrate(trials=a.calibrate), indent=2))
        return 0
    r = demo.run()
    print(f"\n{r['correct']}/{r['scenarios']} verdicts as a reviewer would want")
    return 0 if r["correct"] == r["scenarios"] else 1


def cmd_make_suite(a) -> int:
    from .simulate import make_suite
    d = make_suite(a.cases, a.seed, a.repeats)
    d["prompt"] = a.prompt
    Path(a.out).write_text(json.dumps(d, indent=1) + "\n")
    print(f"wrote {a.cases} cases to {a.out}", file=sys.stderr)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="assay", description="Local-first LLM tracing and eval gates")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run an eval suite against a model; every call is traced")
    r.add_argument("suite")
    r.add_argument("--provider", required=True, help="ollama:<model> | openai:<model> | sim:<profile>")
    r.add_argument("--base-url", help="server URL (Ollama default http://localhost:11434)")
    r.add_argument("--prompt", help="override the suite's prompt file (to test a prompt change)")
    r.add_argument("--repeats", type=int)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--traces", help="SQLite file for traces (default: in memory)")
    r.add_argument("--no-content", action="store_true", help="store only hashes of inputs/outputs (PHI)")
    r.add_argument("--prices", help="JSON {model: [usd_per_1k_in, usd_per_1k_out]}")
    r.add_argument("--out", help="results JSON")
    r.add_argument("--pulse", help="Pulse endpoint, to export traces and metrics")
    r.add_argument("--pulse-key-env", default="PULSE_KEY")
    r.set_defaults(fn=cmd_run)

    g = sub.add_parser("gate", help="compare candidate results with a baseline")
    g.add_argument("baseline")
    g.add_argument("candidate")
    g.add_argument("--alpha", type=float, default=0.05)
    g.add_argument("--min-effect", type=float, default=0.03, help="smallest drop worth blocking (0.03 = 3 points)")
    g.add_argument("--slowdown", type=float, default=0.25)
    g.add_argument("--format", choices=["text", "md", "json"], default="text")
    g.add_argument("--comment", action="store_true", help="post/update the PR comment (GitHub Actions)")
    g.add_argument("--fail-on-warn", action="store_true")
    g.set_defaults(fn=cmd_gate)

    t = sub.add_parser("traces", help="latency, tokens and cost per model and prompt")
    t.add_argument("db")
    t.add_argument("--format", choices=["text", "json"], default="text")
    t.set_defaults(fn=cmd_traces)

    d = sub.add_parser("demo", help="5 scored changes on a simulated model")
    d.add_argument("--calibrate", type=int, metavar="TRIALS", help="measure the gate's false-block rate and power")
    d.set_defaults(fn=cmd_demo)

    m = sub.add_parser("make-suite", help="write the synthetic denial-extraction suite")
    m.add_argument("--out", required=True)
    m.add_argument("--cases", type=int, default=40)
    m.add_argument("--repeats", type=int, default=5)
    m.add_argument("--seed", type=int, default=5)
    m.add_argument("--prompt", default="../prompts/denial_extract.toml")
    m.set_defaults(fn=cmd_make_suite)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (ValueError, KeyError, FileNotFoundError, RuntimeError) as e:
        print(f"assay: {e}", file=sys.stderr)
        return 2
