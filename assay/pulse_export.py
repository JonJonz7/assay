"""Send traces to Pulse (github.com/JonJonz7/pulse): spans as traces, plus
latency/token/cost metrics tagged by model and prompt, so LLM calls sit on the
same dashboards and alert rules as the rest of the system."""
from __future__ import annotations

import gzip
import json
import re
import urllib.error
import urllib.request

from .trace import Tracer

NAME_OK = re.compile(r"[^A-Za-z0-9_ ./:{}\-]")


def _tag(v) -> str:
    return str(v)[:200] if v is not None else ""


def records(tracer: Tracer) -> dict[str, list]:
    spans, metrics = [], []
    for s in tracer.spans():
        attrs = {"kind": s["kind"]}
        for k in ("model", "prompt_id", "prompt_hash", "provider"):
            if s[k]:
                attrs[k] = _tag(s[k])
        if s["tokens_out"] is not None:
            attrs.update(tokens_in=str(s["tokens_in"]), tokens_out=str(s["tokens_out"]))
        if s["error"]:
            attrs["error"] = _tag(s["error"])
        spans.append({"trace_id": s["trace_id"], "span_id": s["span_id"], "parent_id": s["parent_id"],
                      "name": NAME_OK.sub("_", s["name"])[:128], "start": s["start"],
                      "duration_ms": s["duration_ms"], "status": "error" if s["status"] != "ok" else "ok",
                      "attrs": attrs})
        if s["kind"] == "llm":
            tags = {"model": _tag(s["model"]), "prompt": _tag(s["prompt_id"])}
            metrics.append({"name": "llm.latency_ms", "kind": "histogram", "value": s["duration_ms"],
                            "ts": s["start"], "tags": tags})
            metrics.append({"name": "llm.tokens_out", "kind": "counter", "value": s["tokens_out"] or 0,
                            "ts": s["start"], "tags": tags})
            metrics.append({"name": "llm.cost_usd", "kind": "counter", "value": s["cost_usd"] or 0,
                            "ts": s["start"], "tags": tags})
            if s["status"] != "ok":
                metrics.append({"name": "llm.errors", "kind": "counter", "value": 1, "ts": s["start"], "tags": tags})
    return {"spans": spans, "metrics": metrics}


def send(tracer: Tracer, endpoint: str, api_key: str, service: str = "llm", batch: int = 2000) -> dict:
    sent = {}
    for signal, recs in records(tracer).items():
        sent[signal] = 0
        for i in range(0, len(recs), batch):
            body = gzip.compress(json.dumps({"resource": {"service": service}, signal: recs[i:i + batch]}).encode())
            req = urllib.request.Request(f"{endpoint.rstrip('/')}/v1/{signal}", data=body, method="POST",
                                         headers={"Content-Type": "application/json", "Content-Encoding": "gzip",
                                                  "X-Pulse-Key": api_key.strip()})
            try:
                with urllib.request.urlopen(req, timeout=15) as r:
                    if r.status >= 300:
                        raise RuntimeError(f"Pulse answered {r.status}")
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"Pulse rejected {signal}: HTTP {e.code} {e.read()[:200]!r}") from None
            sent[signal] += len(recs[i:i + batch])
    return sent
