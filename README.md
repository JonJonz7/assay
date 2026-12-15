# Assay

**Local-first LLM tracing and eval gates.** Every model call is traced to a SQLite
file. Eval suites are TOML or JSON. A CI gate decides "is this prompt or model
change worse?" like an experiment rather than a scoreboard. No server, no account,
no runtime dependencies. It works with Ollama, any OpenAI-compatible server, or a
hosted API.

Inspired by LangSmith, Langfuse and Arize Phoenix, and built for the case they
handle least well: **private data and a local model**, where traces can't go to
someone else's cloud and "the score went from 0.82 to 0.80" has to be judged
honestly.

```bash
pip install -e .
assay demo                       # 5 scored changes on a simulated model, ~2 s
assay demo --calibrate 200       # measure the gate's own error rates, ~2 min
```

## Why the gate is the point

LLM outputs vary from run to run. Comparing two averages either blocks good
changes, so CI turns flaky and people stop trusting it, or lets real regressions
through. Assay's gate:

| | What it does | Why |
|---|---|---|
| Paired by case | compares each case with itself, before vs after | removes case difficulty, the biggest source of variance |
| Repeats | runs every case N times (default 5) | one sample per case is an anecdote |
| Sign-flip permutation test | exact under "no change", no normality assumption | a p-value you can defend |
| Effect size | blocks only drops of at least 3 points that are also significant | a real 0.4-point drop isn't worth stopping a merge |
| "Inconclusive" | a big but unproven drop warns and asks for more samples | it doesn't guess |
| Critical checks | any new failure of a hard rule (PHI echoed) blocks | constraints aren't statistics |
| Cost and speed | p95 latency, tokens or cost up more than 25% warns | same answers, bigger bill |

### Measured error rates (simulated model, 40 cases × 5 samples)

| Situation | Blocked | Warned |
|---|---|---|
| Nothing changed (200 trials) | **3.0%** (target ≤ 5%) | 3.5% |
| True drop of 8.6 points | 66% | 18% |
| True drop of 14.9 points | 94% | 6% |
| True drop of 26.9 points | 100% | 0% |

So with this suite size it reliably catches drops of about 15 points. Smaller
regressions need more cases or repeats, and the gate says so instead of
pretending. These rates come from a simulator with known error rates, which is
the only way to measure a test's false-alarm rate. They describe the gate, not
any particular model.

### Demo: five changes, scored

| Change | Pass rate | Verdict | Why |
|---|---|---|---|
| reworded prompt, same model | 80.5% → 84.5% | pass | +4 points is noise here, correctly not called a win |
| smaller, faster model | 80.5% → 61.0% | **block** | −19.5 points, 95% CI −26.5 to −12.5, p < 0.001 |
| prompt edit drops the JSON instruction | 80.5% → 64.0% | **block** | −16.5 points |
| verbose model, same answers | 80.5% → 84.5% | review | p95 latency +78%, output tokens +188% |
| model sometimes echoes the patient's name | 80.5% → 82.5% | **block** | 8 new critical failures, though the pass rate *rose* |

The last row is why critical checks exist: a pass-rate gate would have
approved shipping PHI.

## The task

The demo task is a real revenue-cycle chore: read a payer denial note and return
JSON with the CARC code, the denied amount, a category, and whether it's worth
appealing. `examples/denials.json` has 40 synthetic notes (fictional names,
generated) with checks on every field. A critical check makes sure the
patient's name is never echoed.

## Run it against a real model

```bash
assay run examples/denials.json --provider ollama:qwen3.5:4b --base-url http://localhost:11434 \
  --traces traces.db --out baseline.json
assay run examples/denials.json --provider ollama:qwen3.5:4b --prompt prompts/denial_extract_v2.toml \
  --traces traces.db --out candidate.json
assay gate baseline.json candidate.json          # exit 1 on block
assay traces traces.db                           # p50/p95 latency, tokens, tok/s, cost per model and prompt
```

`--provider openai:<model> --base-url http://host/v1` works for llama.cpp, vLLM, LM
Studio or a hosted API (key from `ASSAY_API_KEY`). `--no-content` stores only
SHA-256 hashes of inputs and outputs, for PHI. Otherwise content is scrubbed
(names, DOB, member ids, emails, phones, SSNs, Luhn-valid cards, API keys)
before it's written.

## Traces into Pulse

```bash
PULSE_KEY=... assay run ... --pulse http://localhost:4319
```

Spans go to [Pulse](https://github.com/JonJonz7/pulse) as traces, plus
`llm.latency_ms`, `llm.tokens_out`, `llm.cost_usd` and `llm.errors` tagged by model
and prompt. LLM calls then share the same dashboards and alert rules as the rest
of the system. Verified against a running Pulse server.

## In CI

[examples/eval-gate.yml](examples/eval-gate.yml): on a PR that touches prompts,
run the suite on a self-hosted runner next to the model, gate it against
`baselines/`, and post one sticky PR comment that updates on every push.

## Layout

| File | Role |
|---|---|
| `assay/trace.py` | spans in SQLite, nested via contextvars; model-call spans with tokens, cost, latency |
| `assay/scrub.py` | redaction before storage |
| `assay/providers.py` | Ollama, OpenAI-compatible, retries with jittered backoff |
| `assay/prompts.py` | prompt files; identity = hash of content, not the version string |
| `assay/checks.py` | deterministic checks, tolerant JSON extraction |
| `assay/suite.py` | suites, repeats, parallel runs; a failed call is a failed sample, not a crash |
| `assay/gate.py` | the statistics and the verdict |
| `assay/simulate.py` | synthetic notes and a seeded stand-in model for calibration |
| `assay/pulse_export.py`, `assay/github.py` | Pulse export, sticky PR comment |

`python -m pytest -q`: 26 tests, including fake Ollama, OpenAI-compatible, Pulse and
GitHub servers. Design notes: [docs/DESIGN.md](docs/DESIGN.md).

## Limits

- Checks are deterministic. There's no LLM-as-judge yet. Free-text quality
  (summaries) needs one, and a judge brings its own bias to calibrate.
- No live-model numbers are published yet. The PC that hosts the local model was
  offline when this was built. The suite and providers are tested against fake
  servers with the real request and response shapes.
- In simulation, model-call spans carry the simulated latency, so a parent eval
  span can be shorter than its child.
- Synthetic data only. The names in the notes are generated.
