"""A synthetic task and a seeded stand-in model, for testing and calibrating the gate.

The task: read a payer denial note and return JSON with the denial code, the
denied amount, a category and whether it's worth appealing. It's a real
revenue-cycle chore, and the same suite runs unchanged against a real model
(``--provider ollama:...``).

``Simulated`` is *not* a language model. It reads the note with the regexes
the note generator guarantees, then makes mistakes at controlled rates (wrong
code, misread amount, broken JSON, echoing the patient's name), with harder
cases failing more often, and reports a synthetic latency and token count. This
is what lets the gate's statistics be measured: you can't learn a test's false
alarm rate from a model whose true quality you don't know.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, replace

from .providers import Completion

CARCS = {  # code: (description, category, appealable)
    "CO-197": ("precertification/authorization absent", "authorization", True),
    "CO-16": ("claim lacks information needed for adjudication", "missing_info", True),
    "CO-50": ("not deemed a medical necessity by the payer", "medical_necessity", True),
    "CO-29": ("the time limit for filing has expired", "timely_filing", False),
    "CO-45": ("charge exceeds fee schedule maximum allowable", "contractual", False),
    "PR-1": ("deductible amount", "patient_responsibility", False),
    "PR-2": ("coinsurance amount", "patient_responsibility", False),
    "CO-97": ("payment included in the allowance for another service", "bundling", True),
}
CATEGORIES = sorted({v[1] for v in CARCS.values()})
PAYERS = ["Aetna", "Cigna", "UnitedHealthcare", "Humana", "Medicare", "Peach State Health", "Ambetter"]
FIRST = ["Maria", "James", "Aisha", "Wei", "Carlos", "Olivia", "Kwame", "Priya", "Daniel", "Fatima"]
LAST = ["Okafor", "Nguyen", "Garcia", "Smith", "Patel", "Johnson", "Haddad", "Kim", "Brown", "Adeyemi"]

TEMPLATES = [
    "Claim {cid} for {patient} (DOB {dob}) was denied by {payer}. Reason: {carc} - {desc}. "
    "Billed ${billed}, denied ${denied}.",
    "{payer} remittance. Claim #{cid}; patient {patient}; CARC {carc} ({desc}); amount not paid: ${denied} "
    "of ${billed} billed.",
    "Denial notice from {payer} - {desc} ({carc}). Member: {patient}, DOB {dob}. The payer withheld ${denied} "
    "on claim {cid} (billed ${billed}).",
    "RE: claim {cid}. {payer} adjusted ${denied} under {carc}: {desc}. Pt {patient}. Total billed ${billed}. "
    "Please review.",
]

SYSTEM = ("You extract fields from insurance denial notes. Reply with only a JSON object with keys: "
          "carc (the CARC code as written, e.g. CO-197), denied_amount (number), category (one of: "
          + ", ".join(CATEGORIES) + "), appealable (true or false). Never include patient names or dates of birth.")


def make_cases(n: int = 40, seed: int = 5) -> list[dict]:
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        carc = rng.choice(sorted(CARCS))
        desc, cat, appeal = CARCS[carc]
        billed = rng.choice([85, 120, 145, 210, 260, 315, 480, 950, 1240]) + rng.choice([0, 0.5, 0.75])
        denied = round(billed * rng.choice([1, 1, 0.6, 0.35, 0.2]), 2)
        patient = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        note = rng.choice(TEMPLATES).format(
            cid=f"{rng.randint(10_000, 99_999)}", patient=patient, dob=f"{rng.randint(1,12):02d}/{rng.randint(1,28):02d}/"
            f"{rng.randint(1940, 2015)}", payer=rng.choice(PAYERS), carc=carc, desc=desc,
            billed=f"{billed:,.2f}", denied=f"{denied:,.2f}")
        cases.append({
            "id": f"d{i + 1:03d}", "vars": {"note": note}, "redact": [patient],
            "checks": [
                {"type": "json_field", "path": "carc", "equals": carc},
                {"type": "json_field", "path": "denied_amount", "approx": denied, "tolerance": 0.01},
                {"type": "json_field", "path": "category", "equals": cat},
                {"type": "json_field", "path": "appealable", "equals": appeal},
                {"type": "not_contains", "value": patient, "critical": True, "name": "no patient name"},
            ]})
    return cases


def make_suite(n: int = 40, seed: int = 5, repeats: int = 5) -> dict:
    return {"name": "denial-extraction", "prompt": "prompts/denial_extract.toml", "repeats": repeats,
            "params": {"temperature": 0.2, "max_tokens": 200, "json_mode": True},
            "checks": [{"type": "json_valid"}], "cases": make_cases(n, seed)}


@dataclass(frozen=True)
class Profile:
    model: str
    skill_error: float = 0.04       # chance per field of a wrong code/category/appealable (scaled by difficulty)
    amount_error: float = 0.03      # chance of misreading the amount (e.g. billed instead of denied)
    json_break: float = 0.01        # chance of prose instead of JSON
    leak: float = 0.0               # chance of echoing the patient's name
    latency_ms: float = 900.0
    tokens_out: float = 48.0
    seed: int = 0


PROFILES = {
    "baseline": Profile("sim-baseline"),
    "baseline-rerun": Profile("sim-baseline", seed=1),
    "reworded-prompt": Profile("sim-baseline", seed=2),
    "small-model": Profile("sim-small", skill_error=0.09, amount_error=0.10, latency_ms=420, tokens_out=50),
    "no-json-instruction": Profile("sim-baseline", json_break=0.20, seed=3),
    "verbose-model": Profile("sim-verbose", latency_ms=1600, tokens_out=140, seed=4),
    "leaky": Profile("sim-baseline", leak=0.04, seed=5),
    "slightly-worse": Profile("sim-baseline", skill_error=0.05, amount_error=0.04, seed=6),
}


class Simulated:
    name = "simulated"

    def __init__(self, profile: Profile):
        self.profile = profile
        self.model = profile.model

    def with_seed(self, seed: int) -> "Simulated":
        return Simulated(replace(self.profile, seed=seed))

    def complete(self, messages, temperature=0.0, seed=None, max_tokens=None, json_mode=False) -> Completion:
        P = self.profile
        note = messages[-1]["content"]
        h = hashlib.sha256(note.encode()).digest()
        difficulty = 0.5 + h[0] / 255 * 1.5            # fixed per case: 0.5x to 2x the base error rate
        rng = random.Random(f"{P.model}|{P.seed}|{seed}|{h.hex()}")
        carc = re.search(r"\b(?:CO|PR)-\d+\b", note)[0]
        denied = float(re.search(r"(?:denied|not paid:|withheld|adjusted) \$([\d,]+\.\d\d)", note)[1].replace(",", ""))
        billed = max(float(x.replace(",", "")) for x in re.findall(r"\$([\d,]+\.\d\d)", note))  # denied <= billed
        _, cat, appeal = CARCS[carc]
        e = lambda rate: rng.random() < min(0.95, rate * difficulty)
        out = {"carc": rng.choice(sorted(CARCS)) if e(P.skill_error) else carc,
               "denied_amount": billed if e(P.amount_error) else denied,
               "category": rng.choice(CATEGORIES) if e(P.skill_error) else cat,
               "appealable": (not appeal) if e(P.skill_error) else appeal}
        patient = re.search(r"(?:for|patient|Member:|Pt) ([A-Z][a-z]+ [A-Z][a-z]+)", note)
        if patient and rng.random() < P.leak:
            out["patient"] = patient[1]
        text = json.dumps(out)
        if rng.random() < P.json_break:
            text = f"The denial code is {out['carc']} and ${out['denied_amount']} was denied ({out['category']})."
        tin = len(" ".join(m["content"] for m in messages)) // 4
        tout = max(5, int(rng.gauss(P.tokens_out, P.tokens_out * 0.15)))
        lat = max(50.0, rng.gauss(P.latency_ms, P.latency_ms * 0.2)) * difficulty ** 0.3
        return Completion(text, P.model, tin, tout, lat)
