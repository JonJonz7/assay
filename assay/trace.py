"""Tracing: every model call becomes a span in a local SQLite file.

Spans nest (a request → retrieval → model call → tool call) through a
contextvar, so the tracer works across functions without passing ids around.
Model-call spans carry model, prompt id and hash, tokens in/out, latency,
cost and, unless ``store_content=False``, the scrubbed input and output.

With ``store_content=False`` only SHA-256 hashes of the content are kept, which
is the mode to use with PHI: you can still prove which input produced which
output, without storing either.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from .scrub import scrub

SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
  trace_id TEXT NOT NULL, span_id TEXT PRIMARY KEY, parent_id TEXT,
  name TEXT NOT NULL, kind TEXT NOT NULL, start REAL NOT NULL, duration_ms REAL NOT NULL,
  status TEXT NOT NULL, error TEXT,
  provider TEXT, model TEXT, prompt_id TEXT, prompt_hash TEXT,
  tokens_in INTEGER, tokens_out INTEGER, cost_usd REAL,
  input TEXT, output TEXT, input_sha256 TEXT, output_sha256 TEXT,
  attrs TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS spans_trace ON spans(trace_id);
CREATE INDEX IF NOT EXISTS spans_model ON spans(kind, model, prompt_id);
"""

_current: contextvars.ContextVar = contextvars.ContextVar("assay_span", default=None)


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    kind: str
    start: float
    attrs: dict = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None
    llm: dict = field(default_factory=dict)

    def set(self, **attrs):
        self.attrs.update(attrs)


def sha(text: str | None) -> str | None:
    return hashlib.sha256(text.encode()).hexdigest() if text is not None else None


class Tracer:
    def __init__(self, path: str = ":memory:", store_content: bool = True, prices: dict | None = None,
                 redact_names: tuple[str, ...] = ()):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()
        self.store_content = store_content
        self.prices = prices or {}          # model -> (usd per 1k input, usd per 1k output)
        self.redact_names = redact_names

    @contextmanager
    def span(self, name: str, kind: str = "chain", **attrs):
        parent = _current.get()
        s = Span(parent.trace_id if parent else secrets.token_hex(16), secrets.token_hex(8),
                 parent.span_id if parent else None, name, kind, time.time(), dict(attrs))
        token = _current.set(s)
        t0 = time.perf_counter()
        try:
            yield s
        except BaseException as e:
            s.status, s.error = "error", f"{type(e).__name__}: {e}"[:500]
            raise
        finally:
            _current.reset(token)
            self._write(s, (time.perf_counter() - t0) * 1000)

    def cost(self, model: str, tokens_in: int, tokens_out: int) -> float:
        pin, pout = self.prices.get(model, (0.0, 0.0))
        return round(tokens_in / 1000 * pin + tokens_out / 1000 * pout, 8)

    def llm(self, provider, messages: list[dict], prompt_id: str | None = None, prompt_hash: str | None = None,
            names: tuple[str, ...] = (), **params):
        """Call a provider inside a model-call span and record what happened."""
        with self.span(f"llm {prompt_id or 'call'}", kind="llm") as s:
            text_in = json.dumps(messages, ensure_ascii=False)
            s.llm.update(provider=getattr(provider, "name", type(provider).__name__),
                         model=getattr(provider, "model", None), prompt_id=prompt_id, prompt_hash=prompt_hash,
                         input=text_in, names=names)
            c = provider.complete(messages, **params)
            s.llm.update(model=c.model, tokens_in=c.tokens_in, tokens_out=c.tokens_out, output=c.text,
                         cost_usd=self.cost(c.model, c.tokens_in, c.tokens_out), latency_ms=c.latency_ms)
            s.set(**{k: v for k, v in params.items() if v is not None})
            return c

    def _write(self, s: Span, measured_ms: float):
        L = s.llm
        names = tuple(self.redact_names) + tuple(L.get("names", ()))
        stored_in = scrub(L.get("input"), names) if self.store_content else None
        stored_out = scrub(L.get("output"), names) if self.store_content else None
        # a provider's own latency (e.g. simulated) wins over wall-clock around the call
        dur = L.get("latency_ms", measured_ms)
        row = (s.trace_id, s.span_id, s.parent_id, s.name, s.kind, s.start, dur, s.status, s.error,
               L.get("provider"), L.get("model"), L.get("prompt_id"), L.get("prompt_hash"),
               L.get("tokens_in"), L.get("tokens_out"), L.get("cost_usd"), stored_in, stored_out,
               sha(L.get("input")), sha(L.get("output")), json.dumps(s.attrs, default=str))
        with self.lock:
            self.db.execute("INSERT INTO spans VALUES (" + ",".join("?" * len(row)) + ")", row)

    # -- reading -----------------------------------------------------------

    def summary(self) -> list[dict]:
        """Per model and prompt: calls, errors, latency percentiles, tokens, cost."""
        rows = self.db.execute(
            "SELECT model, prompt_id, duration_ms, status, tokens_in, tokens_out, cost_usd FROM spans "
            "WHERE kind = 'llm' ORDER BY model, prompt_id").fetchall()
        groups: dict = {}
        for m, p, d, st, ti, to, c in rows:
            groups.setdefault((m, p), []).append((d, st, ti or 0, to or 0, c or 0.0))
        out = []
        for (m, p), g in groups.items():
            lat = sorted(x[0] for x in g)
            secs = sum(lat) / 1000
            out.append({"model": m, "prompt_id": p, "calls": len(g), "errors": sum(x[1] != "ok" for x in g),
                        "p50_ms": round(pct(lat, 50), 1), "p95_ms": round(pct(lat, 95), 1),
                        "tokens_in": sum(x[2] for x in g), "tokens_out": sum(x[3] for x in g),
                        "tokens_out_per_s": round(sum(x[3] for x in g) / secs, 1) if secs else None,
                        "cost_usd": round(sum(x[4] for x in g), 6)})
        return out

    def spans(self, trace_id: str | None = None) -> list[dict]:
        cur = self.db.execute("SELECT * FROM spans" + (" WHERE trace_id = ?" if trace_id else "") + " ORDER BY start",
                              (trace_id,) if trace_id else ())
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


def pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)
