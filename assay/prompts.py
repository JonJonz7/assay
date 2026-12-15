"""Prompts live in files, versioned with the code. The hash of the rendered
template (not the version string people forget to bump) identifies a prompt in
traces and results."""
from __future__ import annotations

import hashlib
import string
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Prompt:
    id: str
    system: str
    template: str
    version: str = ""

    @property
    def hash(self) -> str:
        return hashlib.sha256(f"{self.system}\x00{self.template}".encode()).hexdigest()[:12]

    def fields(self) -> set[str]:
        return {f for _, f, _, _ in string.Formatter().parse(self.template) if f}

    def render(self, vars: dict) -> list[dict]:
        missing = self.fields() - set(vars)
        if missing:
            raise KeyError(f"prompt {self.id} needs {sorted(missing)}")
        msgs = [{"role": "system", "content": self.system}] if self.system else []
        return msgs + [{"role": "user", "content": self.template.format(**vars)}]


def parse(text: str) -> Prompt:
    d = tomllib.loads(text)
    unknown = set(d) - {"id", "system", "template", "version"}
    if unknown:
        raise ValueError(f"unknown prompt keys {sorted(unknown)}")
    return Prompt(d["id"], d.get("system", "").strip(), d["template"].strip(), str(d.get("version", "")))


def load(path: str | Path) -> Prompt:
    return parse(Path(path).read_text(encoding="utf-8"))
