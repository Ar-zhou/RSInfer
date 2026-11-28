"""DS1017 DSpark checkpoint preflight reads config and safetensors headers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from models.ds1017_dspark import DSparkSettings, check_checkpoint
from tests.units.support.ds1017 import tiny_config


def config(*, hf: bool = False) -> dict[str, Any]:
    cfg = tiny_config()["text_config"]
    cfg.update({("num_nextn_predict_layers" if hf else "n_mtp_layers"): 2,
                "dspark_block_size": 6, "dspark_noise_token_id": 127,
                "dspark_target_layer_ids": [2, 5], "dspark_markov_rank": 32,
                "compress_ratios": [*cfg["compress_ratios"], 0, 0]})
    return {"text_config": cfg}


def test_dspark_settings_check_the_draft_layout() -> None:
    settings = DSparkSettings.from_hf(config())
    assert settings == DSparkSettings.from_hf(config(hf=True))
    assert (settings.num_layers, settings.block_size, settings.target_layer_ids) == (2, 6, (2, 5))
    assert settings.required_tensors()["mtp.0.main_proj.weight"] == (64, 128)
    assert settings.required_tensors()["mtp.1.confidence_head.proj.weight"] == (1, 96)

    bad = config()
    bad["text_config"]["compress_ratios"][-1] = 2
    with pytest.raises(ValueError, match="window-only"):
        DSparkSettings.from_hf(bad)


def test_dspark_draft_config_uses_its_own_experts_and_window_cache() -> None:
    raw = config()
    raw["text_config"].update(dspark_n_routed_experts=2, dspark_num_experts_per_tok=1)
    settings = DSparkSettings.from_hf(raw)
    draft = settings.draft_config(raw)
    assert draft.num_hidden_layers == 2
    assert draft.compress_ratios == (0, 0)
    assert draft.n_routed_experts == 2
    assert draft.num_experts_per_tok == 1
    assert draft.engram_layer_ids == ()
    assert draft.kv_source_layer_ids == ()

    changed = config(hf=True)
    changed["text_config"]["dspark_block_size"] = 5
    with pytest.raises(ValueError, match="do not match"):
        settings.draft_config(changed)


def test_dspark_checkpoint_headers_are_checked_without_loading_weights(tmp_path: Path) -> None:
    settings = DSparkSettings.from_hf(config())
    expected = settings.required_tensors()
    save_file({name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in expected.items()},
              tmp_path / "draft.safetensors")
    assert check_checkpoint(tmp_path, settings) == []

    broken = dict(expected)
    broken.pop("mtp.1.norm.weight")
    broken["mtp.0.main_proj.weight"] = (64, 64)
    save_file({name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in broken.items()},
              tmp_path / "draft.safetensors")
    assert check_checkpoint(tmp_path, settings) == [
        "mtp.0.main_proj.weight: checkpoint shape (64, 64), expected (64, 128)",
        "missing mtp.1.norm.weight",
    ]
