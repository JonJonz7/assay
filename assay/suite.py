"""Eval suites: cases + checks in TOML (or JSON), run N times each, every call traced.

    name = "denial-extraction"
    prompt = "../prompts/denial_extract.toml"
    repeats = 5                       # LLMs are stochastic: one sample per case is an anecdote
    [params]
    temperature = 0.2
    max_tokens = 200
    json_mode = true
    [[checks]]                        # applied to every case
    type = "json_valid"
    [[cases]]
    id = "d001"
    vars = { note = "Claim 1043 ... denied ... CO-197 ..." }
    redact = ["Jane Roe"]             # scrubbed from stored traces
    checks = [ { type = "json_field", path = "carc", equals = "CO-197" },
               { type = "not_contains", value = "Jane Roe", critical = true } ]
"""
from __future__ import annotations

import datetime as dt
import json
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import checks as ck
from .prompts import Prompt, load as load_prompt
from .trace import Tracer, pct

PARAMS = {"temperature", "max_tokens", "json_mode"}


@dataclass
class Case:
    id: str
    vars: dict
    checks: list[dict]
    redact: tuple[str, ...] = ()


@dataclass
class Suite:
    name: str
    prompt: Prompt
    cases: list[Case]
    repeats: int = 3
    params: dict = field(default_factory=dict)
    seed: int = 1000


def parse(d: dict, base_dir: Path | None, prompt: Prompt | None = None) -> Suite:
    unknown = set(d) - {"name", "prompt", "repeats", "params", "checks", "cases", "seed"}
    if unknown:
        raise ValueError(f"unknown suite keys {sorted(unknown)}")
    bad = set(d.get("params", {})) - PARAMS
    if bad:
        raise ValueError(f"unknown params {sorted(bad)}; allowed {sorted(PARAMS)}")
    prompt = prompt or load_prompt(base_dir / d["prompt"])
    common = [ck.validate(c) for c in d.get("checks", [])]
    cases, seen = [], set()
    for c in d["cases"]:
        extra = set(c) - {"id", "vars", "checks", "redact"}
        if extra:
            raise ValueError(f"case {c.get('id')}: unknown keys {sorted(extra)}")
        if c["id"] in seen:
            raise ValueError(f"duplicate case id {c['id']}")
        seen.add(c["id"])
        missing = prompt.fields() - set(c.get("vars", {}))
        if missing:
            raise ValueError(f"case {c['id']}: prompt needs vars {sorted(missing)}")
        cases.append(Case(str(c["id"]), c.get("vars", {}), common + [ck.validate(x) for x in c.get("checks", [])],
                          tuple(c.get("redact", ()))))
    if not cases:
        raise ValueError("suite has no cases")
    return Suite(d["name"], prompt, cases, int(d.get("repeats", 3)), d.get("params", {}), int(d.get("seed", 1000)))


def load(path: str | Path, prompt: Prompt | None = None) -> Suite:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    d = json.loads(text) if path.suffix == ".json" else tomllib.loads(text)
    return parse(d, path.parent, prompt)


def run(suite: Suite, provider, tracer: Tracer | None = None, workers: int = 1, repeats: int | None = None) -> dict:
    tracer = tracer or Tracer()
    repeats = repeats or suite.repeats
    p = suite.prompt
    jobs = [(c, r) for c in suite.cases for r in range(repeats)]

    def one(job):
        c, r = job
        out = {"repeat": r, "passed": False, "failed": [], "critical_failed": [], "error": None,
               "latency_ms": None, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}
        with tracer.span(f"eval {suite.name}/{c.id}", kind="eval", case=c.id, repeat=r) as s:
            try:
                comp = tracer.llm(provider, p.render(c.vars), prompt_id=p.id, prompt_hash=p.hash, names=c.redact,
                                  seed=suite.seed + r, **suite.params)
            except Exception as e:  # a failed call is a failed sample, not a crashed suite
                out["error"] = f"{type(e).__name__}: {e}"[:300]
                s.set(error=out["error"])
                return c.id, out
            out.update(latency_ms=round(comp.latency_ms, 2), tokens_in=comp.tokens_in, tokens_out=comp.tokens_out,
                       cost_usd=tracer.cost(comp.model, comp.tokens_in, comp.tokens_out))
            for spec in c.checks:
                ok, _why = ck.run(spec, comp.text)
                if not ok:
                    out["failed"].append(ck.label(spec))
                    if spec.get("critical"):
                        out["critical_failed"].append(ck.label(spec))
            out["passed"] = not out["failed"]
            s.set(passed=out["passed"])
        return c.id, out

    t0 = time.perf_counter()
    started = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        done = list(ex.map(one, jobs))
    cases = {c.id: {"runs": []} for c in suite.cases}
    for cid, out in done:
        cases[cid]["runs"].append(out)
    for c in cases.values():
        c["runs"].sort(key=lambda r: r["repeat"])
        c["pass_rate"] = sum(r["passed"] for r in c["runs"]) / len(c["runs"])
    runs = [r for c in cases.values() for r in c["runs"]]
    lat = sorted(r["latency_ms"] for r in runs if r["latency_ms"] is not None)
    fails: dict = {}
    for r in runs:
        for f in r["failed"]:
            fails[f] = fails.get(f, 0) + 1
    ok_runs = [r for r in runs if not r["error"]]
    return {
        "suite": suite.name, "prompt_id": p.id, "prompt_hash": p.hash,
        "provider": getattr(provider, "name", type(provider).__name__), "model": getattr(provider, "model", None),
        "repeats": repeats, "params": suite.params, "started_utc": started,
        "duration_s": round(time.perf_counter() - t0, 2),
        "summary": {
            "pass_rate": round(sum(c["pass_rate"] for c in cases.values()) / len(cases), 4),
            "calls": len(runs), "errors": sum(1 for r in runs if r["error"]),
            "critical_failures": sum(len(r["critical_failed"]) for r in runs),
            "p50_ms": round(pct(lat, 50), 1), "p95_ms": round(pct(lat, 95), 1),
            "tokens_out_mean": round(sum(r["tokens_out"] for r in ok_runs) / len(ok_runs), 1) if ok_runs else 0,
            "cost_usd": round(sum(r["cost_usd"] for r in runs), 6),
            "check_failures": dict(sorted(fails.items(), key=lambda kv: -kv[1])),
        },
        "cases": cases,
    }
