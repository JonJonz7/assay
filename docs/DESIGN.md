# Assay: design notes

## 1. What problem, for whom

Teams putting an LLM into a workflow (here, reading insurance denial notes) change
prompts and models constantly. Each change can quietly make answers worse. The
hosted tools (LangSmith, Langfuse, Phoenix) trace calls and run evals, but:

1. **Private data.** Traces hold the inputs. In healthcare that is PHI, and sending
   it to a third-party trace store needs a BAA. Assay stores traces in a local
   SQLite file, scrubbed or hashed.
2. **Noisy scores.** Most eval dashboards show averages. Teams then either
   over-react to noise or ignore real drops. Assay's gate is a statistical test
   with measured error rates.

## 2. Tracing

- A span has trace id, span id, parent, kind (`chain`, `llm`, `eval`), timing,
  status and attributes. Nesting uses a `contextvars.ContextVar`, so a span
  opened in one function becomes the parent of model calls made deeper down,
  including in threads started inside it.
- Model-call spans add provider, model, prompt id and prompt hash, tokens in and
  out, cost (from a price table; local models cost $0), and input and output.
- **Content policy.** By default content is scrubbed before it is written. With
  `--no-content`, only SHA-256 hashes are kept. You can still prove that this
  input produced that output, without storing either.
- SQLite in WAL mode, one connection behind a lock. Plenty for eval runs and a
  single service. A high-volume production service should ship to Pulse instead.

## 3. Prompts

A prompt's identity is the SHA-256 of its system text and template, not its
`version` field. People forget to bump versions; hashes don't forget.

## 4. Suites and checks

- Every case runs `repeats` times with seeds `seed + r`. Ollama honours the seed,
  so repeats are different samples, reproducible run to run.
- Checks are deterministic. JSON is extracted tolerantly (code fences, prose
  around it), because a model that wraps correct JSON in a sentence has a
  formatting problem, not a knowledge problem. The `json_valid` check still
  catches it when no object can be found.
- A provider error (timeout, server down) is a failed sample with the error
  recorded. One bad call doesn't lose a 200-call run.

## 5. The gate

For each case i, d_i = candidate pass rate − baseline pass rate.

- **Test.** Sign-flip permutation on mean(d). Under H0 (no change) each d_i is
  symmetric about 0, so flipping signs enumerates the null exactly. It's exact
  up to 16 non-zero cases, Monte Carlo (20,000 flips) above that. One-sided.
- **CI.** Bootstrap over cases, 95%.
- **Block** if mean(d) ≤ −min_effect (3 points) and p < 0.05.
- **Warn (inconclusive)** if mean(d) ≤ −2 × min_effect but p ≥ 0.05. Calibration
  first used 1 × min_effect. That warned on **17.5%** of no-change comparisons,
  because a 3-point swing is normal noise at 40 × 5. At 2 × the rate fell to
  **3.5%**.
- **Critical checks** block on any case that newly fails one. A critical failure
  already present in the baseline isn't new and doesn't block (fix it
  separately), so the gate measures the change, not the backlog.
- **Cost and speed**: p95 latency, mean output tokens and cost up more than 25%
  warn.

### Calibration (`assay demo --calibrate 200`)

Simulated model, 40 cases × 5 samples, independent seeds for each side:

| True change | Blocked | Warned |
|---|---|---|
| none (200 trials) | 3.0% | 3.5% |
| −8.6 points | 66% | 18% |
| −14.9 points | 94% | 6% |
| −26.9 points | 100% | 0% |

The simulator is not a language model. It reads notes with the generator's own
patterns and makes mistakes at set rates, with per-case difficulty so errors
cluster the way real ones do. That is exactly what calibration needs: a system
whose true quality is known.

## 6. What I'd add next

- An LLM-as-judge check for free-text outputs, calibrated against human labels
  (judge agreement, position bias).
- Sequential testing: stop early once the evidence is clear, to save GPU time.
- Per-slice gates (by payer or note template): a drop in one slice can hide
  inside a flat average.
- Live numbers from the local model on the PC (qwen3.5:4b on an RX 5700).
