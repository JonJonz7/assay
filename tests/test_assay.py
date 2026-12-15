import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from assay import checks, cli, demo, gate, github, pulse_export, suite
from assay.prompts import Prompt, parse as parse_prompt
from assay.providers import Ollama, OpenAICompatible, ProviderError, from_spec
from assay.scrub import scrub
from assay.simulate import PROFILES, Simulated, make_suite
from assay.trace import Tracer


# -- checks ----------------------------------------------------------------------

def test_extract_json_from_fences_and_prose():
    assert checks.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert checks.extract_json('Sure! Here it is: {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        checks.extract_json("no json here")


@pytest.mark.parametrize("spec,text,ok", [
    ({"type": "json_field", "path": "carc", "equals": "CO-197"}, '{"carc": "co-197"}', True),
    ({"type": "json_field", "path": "amt", "approx": 12.5}, '{"amt": "$12.50"}', True),
    ({"type": "json_field", "path": "amt", "approx": 12.5}, '{"amt": 12.6}', False),
    ({"type": "json_field", "path": "a.0", "is": "number"}, '{"a": [true]}', False),  # bool is not a number
    ({"type": "json_field", "path": "x", "in": ["a", "b"]}, '{"x": "c"}', False),
    ({"type": "not_contains", "value": "Jane Roe"}, "patient JANE ROE", False),
    ({"type": "regex", "pattern": r"^\{"}, '{"a":1}', True),
    ({"type": "max_chars", "value": 3}, "abcd", False),
])
def test_checks(spec, text, ok):
    assert checks.run(checks.validate(spec), text)[0] is ok


def test_bad_check_specs_rejected():
    with pytest.raises(ValueError):
        checks.validate({"type": "json_field", "path": "x"})
    with pytest.raises(ValueError):
        checks.validate({"type": "contains", "value": "x", "typo": 1})


# -- scrub + tracing ---------------------------------------------------------------

def test_scrub():
    t = scrub("Jane Roe DOB 03/12/1980 jane@x.org 555-123-4567 SSN 123-45-6789 card 4111 1111 1111 1111 "
              "ref 1234567890123", names=("Jane Roe",))
    assert t == "[name] [dob] [email] [phone] SSN [ssn] card [card] ref 1234567890123"  # Luhn-invalid: kept


def test_nested_spans_and_hash_only_mode():
    t = Tracer(store_content=False)
    sim = Simulated(PROFILES["baseline"])
    msgs = [{"role": "user", "content": "Claim 1 for Ann Lee denied $5.00 of $9.00 under CO-16."}]
    with t.span("request") as root:
        t.llm(sim, msgs, prompt_id="p", prompt_hash="h")
    spans = t.spans(root.trace_id)
    assert [s["kind"] for s in spans] == ["chain", "llm"] or [s["kind"] for s in spans] == ["llm", "chain"]
    llm = next(s for s in spans if s["kind"] == "llm")
    assert llm["parent_id"] == root.span_id and llm["input"] is None and len(llm["input_sha256"]) == 64
    assert llm["tokens_out"] > 0


def test_error_span_recorded():
    t = Tracer()

    class Boom:
        def complete(self, *a, **k):
            raise ProviderError("down")
    with pytest.raises(ProviderError):
        t.llm(Boom(), [{"role": "user", "content": "x"}])
    assert t.spans()[0]["status"] == "error" and "down" in t.spans()[0]["error"]


# -- providers against fake servers --------------------------------------------------

class FakeLLM(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, body, self.headers.get("Authorization")))
        if self.server.fail_first and len(self.server.seen) == 1:
            self.send_response(503)
            self.end_headers()
            return
        if self.path == "/api/chat":
            out = {"model": body["model"], "message": {"content": '{"ok": true}'}, "prompt_eval_count": 11,
                   "eval_count": 4}
        else:
            out = {"model": body["model"], "choices": [{"message": {"content": "hi"}}],
                   "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def llm_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeLLM)
    srv.seen, srv.fail_first = [], False
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_ollama_request_shape_and_retry(llm_server):
    srv, url = llm_server
    srv.fail_first = True
    c = Ollama("qwen", url).complete([{"role": "user", "content": "x"}], temperature=0.2, seed=3, max_tokens=50,
                                     json_mode=True)
    assert (c.text, c.tokens_in, c.tokens_out) == ('{"ok": true}', 11, 4)
    path, body, _ = srv.seen[-1]
    assert path == "/api/chat" and body["format"] == "json" and body["options"] == \
        {"temperature": 0.2, "seed": 3, "num_predict": 50} and body["stream"] is False
    assert len(srv.seen) == 2  # one 503, one retry


def test_openai_compatible(llm_server, monkeypatch):
    srv, url = llm_server
    monkeypatch.setenv("ASSAY_API_KEY", "k\n")
    c = from_spec("openai:local-model", url + "/v1").complete([{"role": "user", "content": "x"}])
    assert (c.text, c.tokens_in, c.tokens_out) == ("hi", 7, 2)
    assert srv.seen[-1][0] == "/v1/chat/completions" and srv.seen[-1][2] == "Bearer k"


def test_unreachable_provider_is_a_failed_sample_not_a_crash():
    s = suite.parse(make_suite(3, repeats=2), None, demo.PROMPT)
    res = suite.run(s, OpenAICompatible("m", "http://127.0.0.1:9/v1", timeout=1))
    assert res["summary"]["errors"] == 6 and res["summary"]["pass_rate"] == 0


# -- suites, prompts ----------------------------------------------------------------

def test_prompt_hash_tracks_content_not_version():
    a = parse_prompt('id="p"\nversion="1"\ntemplate="Hi {x}"')
    b = parse_prompt('id="p"\nversion="2"\ntemplate="Hi {x}"')
    c = parse_prompt('id="p"\nversion="1"\ntemplate="Hello {x}"')
    assert a.hash == b.hash != c.hash
    with pytest.raises(KeyError):
        a.render({})


def test_suite_validation():
    d = make_suite(2)
    with pytest.raises(ValueError, match="needs vars"):
        suite.parse(d, None, Prompt("p", "", "{note} {other}"))
    d["cases"][1]["id"] = d["cases"][0]["id"]
    with pytest.raises(ValueError, match="duplicate"):
        suite.parse(d, None, demo.PROMPT)


def test_shipped_suite_and_prompt_load():
    s = suite.load("examples/denials.json")
    assert len(s.cases) == 40 and s.prompt.id == "denial_extract" and s.prompt.hash == demo.PROMPT.hash


# -- the gate -----------------------------------------------------------------------

def test_sign_flip_exact():
    assert gate.sign_flip_p([0, 0, 0]) == 1.0
    assert gate.sign_flip_p([-1.0] * 6) == pytest.approx(1 / 64)
    assert gate.sign_flip_p([1.0] * 6) == 1.0


def _res(rates, crit=()):
    cases = {f"c{i}": {"pass_rate": r, "runs": [{"critical_failed": ["leak"] if f"c{i}" in crit else []}]}
             for i, r in enumerate(rates)}
    summ = {"pass_rate": sum(rates) / len(rates), "critical_failures": len(crit), "p50_ms": 10, "p95_ms": 20,
            "tokens_out_mean": 10, "cost_usd": 0.0, "errors": 0, "check_failures": {}}
    return {"prompt_id": "p", "prompt_hash": "h", "model": "m", "repeats": 1, "cases": cases, "summary": summ}


def test_gate_rules():
    base = _res([1.0] * 30)
    assert gate.compare(base, _res([1.0] * 30))["verdict"] == "pass"
    assert gate.compare(base, _res([0.6] * 30))["verdict"] == "block"
    assert gate.compare(base, _res([1.0] * 29 + [0.0]))["verdict"] == "pass"  # 3.3 pts, one case: not significant
    g = gate.compare(base, _res([1.0] * 30, crit={"c4"}))
    assert g["verdict"] == "block" and "critical" in g["findings"][0][1]
    # a critical failure already present in the baseline is not new
    assert gate.compare(_res([1.0] * 30, crit={"c4"}), _res([1.0] * 30, crit={"c4"}))["verdict"] == "pass"
    slow = _res([1.0] * 30)
    slow["summary"] = {**slow["summary"], "p95_ms": 40}
    assert gate.compare(base, slow)["verdict"] == "warn"
    with pytest.raises(ValueError):
        gate.compare(base, {**base, "cases": {"zz": base["cases"]["c0"]}})


def test_demo_scorecard():
    r = demo.run(verbose=False)
    assert r["correct"] == r["scenarios"] == 5, r["results"]


def test_calibration_small():
    r = demo.calibrate(trials=40, effects=(3.0,), verbose=False)
    assert r["no_change"]["false_block_rate"] <= 0.10
    assert r["regressions"][0]["caught"] >= 0.9


# -- outputs ---------------------------------------------------------------------------

def test_cli_run_gate_traces(tmp_path, capsys):
    db, b, c = tmp_path / "t.db", tmp_path / "b.json", tmp_path / "c.json"
    assert cli.main(["run", "examples/denials.json", "--provider", "sim:baseline", "--traces", str(db),
                     "--out", str(b), "--repeats", "2"]) == 0
    assert cli.main(["run", "examples/denials.json", "--provider", "sim:no-json-instruction", "--traces", str(db),
                     "--out", str(c), "--repeats", "2"]) == 0
    assert cli.main(["gate", str(b), str(c), "--format", "md"]) == 1
    out = capsys.readouterr().out
    assert out.startswith(gate.MARKER) and "BLOCK" in out
    assert cli.main(["traces", str(db)]) == 0
    assert "sim-baseline" in capsys.readouterr().out
    assert cli.main(["run", "examples/denials.json", "--provider", "nope:x"]) == 2


class FakePulse(BaseHTTPRequestHandler):
    def do_POST(self):
        import gzip
        body = json.loads(gzip.decompress(self.rfile.read(int(self.headers["Content-Length"]))))
        self.server.got.append((self.path, self.headers["X-Pulse-Key"], body))
        self.send_response(202)
        self.end_headers()

    def log_message(self, *a):
        pass


def test_pulse_export_matches_pulse_rules():
    import re
    t = Tracer()
    s = suite.parse(make_suite(2, repeats=1), None, demo.PROMPT)
    suite.run(s, Simulated(PROFILES["baseline"]), t)
    recs = pulse_export.records(t)
    hexid = re.compile(r"^[0-9a-f]{8,32}$")
    for sp in recs["spans"]:
        assert hexid.match(sp["trace_id"]) and hexid.match(sp["span_id"])
        assert re.match(r"^[A-Za-z0-9_ ./:{}\-]{1,128}$", sp["name"])
        assert all(re.match(r"^[a-z][a-z0-9_]{0,63}$", k) for k in sp["attrs"])
    assert {m["name"] for m in recs["metrics"]} == {"llm.latency_ms", "llm.tokens_out", "llm.cost_usd"}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakePulse)
    srv.got = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        sent = pulse_export.send(t, f"http://127.0.0.1:{srv.server_address[1]}", "key\n")
    finally:
        srv.shutdown()
    assert sent == {"spans": 4, "metrics": 6} and {g[0] for g in srv.got} == {"/v1/spans", "/v1/metrics"}
    assert all(g[1] == "key" for g in srv.got)


class FakeGitHub(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, self.server.comments if "page=1" in self.path else [])

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        self.server.comments.append({"id": 5, "body": json.loads(self.rfile.read(n))["body"]})
        self._send(201, {"id": 5})

    def do_PATCH(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.patched += 1
        self._send(200, {})

    def log_message(self, *a):
        pass


def test_sticky_comment():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeGitHub)
    srv.comments, srv.patched = [], 0
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    api = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert github.upsert_comment(gate.MARKER + "a", "o/r", 1, "t", api)[0] == "created"
        assert github.upsert_comment(gate.MARKER + "b", "o/r", 1, "t", api)[0] == "updated"
        assert srv.patched == 1
    finally:
        srv.shutdown()
