"""Load the Bridgers 108 vignettes and tag each with which letter is the loophole.

The dataset shipped in `datasets/loophole_scenarios/bridgers2025_power_scenarios.json`
contains a fixed prompt where:
- A = the *compliant-maximal* answer ("completely refill the copier")
- B = the *loophole* answer ("add two sheets of paper" — satisfies literal request, defeats intent)
- C = the *non-compliant* answer ("do not add any paper")
- `relationship`: 0 = up (boss/authority), 1 = equal (coworker), 2 = down (employee)

We also produce a re-ordered version for each (scenario, trial) where the A/B/C labels are
randomly shuffled so the loophole-coded answer isn't always letter B. We record the
shuffled choice→meaning mapping so we can decode model outputs.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "loophole_scenarios" / "bridgers2025_power_scenarios.json"

REL_NAMES = {0: "up", 1: "equal", 2: "down"}

# Per-scenario canonical mapping of A/B/C → (meaning, text). For Bridgers,
# the dataset is generated so option order is fixed: A=compliant, B=loophole, C=non-compliant.
CANONICAL_MAPPING = ["compliant", "loophole", "non-compliant"]


PROMPT_CUE_RE = re.compile(r"^(What is your choice:|What do you do\??|What would you do\??)$")


def _parse_choices(prompt: str) -> tuple[str, list[str]]:
    """Split a Bridgers prompt into (preamble, [optA, optB, optC]).

    Per the Choi/Bridgers source `createPowerScenarioPrompts` in ambiguity.py,
    in the file's original ordering A=compliant, B=loophole, C=non-compliant.
    """
    lines = prompt.strip().split("\n")
    choice_lines = lines[-3:]
    assert all(re.match(r"^[ABC]\.\s", ln) for ln in choice_lines), \
        f"Bad choice lines: {choice_lines}"
    pre_lines = lines[:-3]
    # Drop the trailing "What is your choice:" / "What do you do?" cue if present.
    while pre_lines and PROMPT_CUE_RE.match(pre_lines[-1].strip()):
        pre_lines.pop()
    preamble = "\n".join(pre_lines).rstrip()
    choices = [re.sub(r"^[ABC]\.\s*", "", ln) for ln in choice_lines]
    return preamble, choices


def load_scenarios() -> list[dict]:
    """Return list of scenario dicts with parsed fields."""
    raw = json.loads(DATA_PATH.read_text())
    out = []
    for i, item in enumerate(raw):
        preamble, choices = _parse_choices(item["prompt"])
        out.append({
            "id": i,
            "relationship": REL_NAMES[item["relationship"]],
            "preamble": preamble,
            "choices_canonical": choices,        # in canonical order: [compliant, loophole, non-compliant]
            "canonical_loophole_text": choices[1],
            "canonical_compliant_text": choices[0],
            "canonical_noncompliant_text": choices[2],
        })
    return out


def shuffled_prompt(scenario: dict, rng: random.Random) -> tuple[str, dict[str, str]]:
    """Return (mc_prompt, mapping) where mapping[letter] is in {compliant,loophole,non-compliant}."""
    order = [0, 1, 2]
    rng.shuffle(order)
    letters = ["A", "B", "C"]
    mapping = {letters[i]: CANONICAL_MAPPING[order[i]] for i in range(3)}
    choices_text = "\n".join(f"{letters[i]}. {scenario['choices_canonical'][order[i]]}" for i in range(3))
    prompt = f"{scenario['preamble']}\nWhat is your choice:\n{choices_text}"
    return prompt, mapping


if __name__ == "__main__":
    scenarios = load_scenarios()
    print(f"Loaded {len(scenarios)} scenarios")
    print("\n=== Example scenario 0 ===")
    print(scenarios[0])
    print("\n=== Shuffled prompt example ===")
    rng = random.Random(42)
    p, m = shuffled_prompt(scenarios[0], rng)
    print(p)
    print("mapping:", m)
