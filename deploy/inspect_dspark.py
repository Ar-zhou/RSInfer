"""Inspect the DS1017 checkpoint's DSpark configuration and draft weights.

    python deploy/inspect_dspark.py /path/to/DeepSeek-V4.1-Flash-1017
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "engine"))

from models.ds1017_dspark import DSparkSettings, check_checkpoint  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python deploy/inspect_dspark.py MODEL_DIR", file=sys.stderr)
        return 2
    model = Path(argv[0]).resolve()
    try:
        config = json.loads((model / "config.json").read_text())
        settings = DSparkSettings.from_hf(config)
        draft = settings.draft_config(config)
        issues = check_checkpoint(model, settings)
    except (OSError, ValueError, KeyError) as exc:
        print(f"{model}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"model": str(model), "block_size": settings.block_size,
                      "draft_layers": settings.num_layers, "target_layer_ids": settings.target_layer_ids,
                      "draft_experts": draft.n_routed_experts,
                      "draft_experts_per_token": draft.num_experts_per_tok,
                      "issues": issues}, indent=2))
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
