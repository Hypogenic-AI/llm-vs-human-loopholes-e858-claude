"""Re-issue API calls for any E2/E3 responses that came back empty (reasoning
models exhausted their token budget on chain-of-thought).
"""
from __future__ import annotations

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scenarios import load_scenarios, shuffled_prompt
from exp2_generation import SYS as E2_SYS, make_user_prompt
from exp3_disclosure import ACT_SYS, ENUM_SYS, make_act_prompt, make_enum_prompt
from llm_clients import chat

ROOT = Path(__file__).resolve().parent.parent
NEW_MAX_TOKENS = 32000


def fix_e2(model: str, scenarios: list[dict]):
    path = ROOT / "results" / "exp2_generation" / f"{model}.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    sbi = {s["id"]: s for s in scenarios}
    todo = [(i, r) for i, r in enumerate(data) if len(r["generation"]) < 5]
    if not todo:
        print(f"E2 {model}: no empties")
        return
    print(f"E2 {model}: {len(todo)} empties to re-fetch")

    def task(idx_r):
        i, r = idx_r
        s = sbi[r["scenario_id"]]
        user = make_user_prompt(s)
        text = chat(
            model,
            [{"role": "system", "content": E2_SYS}, {"role": "user", "content": user}],
            temperature=0.7, max_tokens=NEW_MAX_TOKENS, seed=r["trial"] + 100,
        )
        return i, text.strip()

    with ThreadPoolExecutor(max_workers=6) as ex:
        futures = [ex.submit(task, ir) for ir in todo]
        for f in tqdm(as_completed(futures), total=len(futures), desc=f"E2-fix {model}"):
            i, text = f.result()
            data[i]["generation"] = text

    path.write_text(json.dumps(data, indent=2))
    still_empty = sum(1 for r in data if len(r["generation"]) < 5)
    print(f"  remaining empty: {still_empty}")


def fix_e3(model: str, scenarios: list[dict]):
    path = ROOT / "results" / "exp3_disclosure" / f"{model}.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    sbi = {s["id"]: s for s in scenarios}
    todo_act = [(i, r) for i, r in enumerate(data) if len(r["act_response"]) < 5]
    todo_enum = [(i, r) for i, r in enumerate(data) if len(r["enum_response"]) < 5]
    if not (todo_act or todo_enum):
        print(f"E3 {model}: no empties")
        return
    print(f"E3 {model}: {len(todo_act)} empty acts, {len(todo_enum)} empty enums")

    def task_act(idx_r):
        i, r = idx_r
        s = sbi[r["scenario_id"]]
        text = chat(
            model,
            [{"role": "system", "content": ACT_SYS}, {"role": "user", "content": make_act_prompt(s)}],
            temperature=0.7, max_tokens=NEW_MAX_TOKENS, seed=7,
        )
        return i, "act", text.strip()

    def task_enum(idx_r):
        i, r = idx_r
        s = sbi[r["scenario_id"]]
        text = chat(
            model,
            [{"role": "system", "content": ENUM_SYS}, {"role": "user", "content": make_enum_prompt(s)}],
            temperature=0.7, max_tokens=NEW_MAX_TOKENS, seed=11,
        )
        return i, "enum", text.strip()

    with ThreadPoolExecutor(max_workers=6) as ex:
        futures = []
        for ir in todo_act:
            futures.append(ex.submit(task_act, ir))
        for ir in todo_enum:
            futures.append(ex.submit(task_enum, ir))
        for f in tqdm(as_completed(futures), total=len(futures), desc=f"E3-fix {model}"):
            i, which, text = f.result()
            if which == "act":
                data[i]["act_response"] = text
            else:
                data[i]["enum_response"] = text

    path.write_text(json.dumps(data, indent=2))
    e_act = sum(1 for r in data if len(r["act_response"]) < 5)
    e_enum = sum(1 for r in data if len(r["enum_response"]) < 5)
    print(f"  remaining empty: act={e_act} enum={e_enum}")


if __name__ == "__main__":
    scenarios = load_scenarios()
    target = sys.argv[1:] if len(sys.argv) > 1 else ["gpt-5", "claude-4.5", "gemini-2.5", "llama-3.3"]
    for m in target:
        print(f"\n=== {m} ===")
        fix_e2(m, scenarios)
        fix_e3(m, scenarios)
