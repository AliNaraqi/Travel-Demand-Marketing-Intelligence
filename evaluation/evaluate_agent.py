from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.assistant import select_tool


def main() -> None:
    cases = json.loads((ROOT / "evaluation" / "benchmark_questions.json").read_text())
    failures = []
    for case in cases:
        actual = select_tool(case["question"])
        if actual != case["tool"]:
            failures.append(f"{case['id']}: expected {case['tool']}, routed to {actual}")
    print(f"Checked {len(cases)} benchmark questions.")
    if failures:
        print("\n".join(failures))
        raise SystemExit(1)
    print("Tool routing matched every benchmark question.")


if __name__ == "__main__":
    main()
