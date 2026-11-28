# SPDX-License-Identifier: Apache-2.0
"""Configuration and checkpoint preflight for the DS1017 DSpark draft.

The DSpark draft is stored as ``mtp.<stage>`` in the target checkpoint. The
runtime must not infer stage count or tensor shapes from the target backbone:
its attention cache and confidence head have their own layout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safetensors import safe_open

from models.ds1017_config import DSConfig


@dataclass(frozen=True)
class DSparkSettings:
    block_size: int
    noise_token_id: int
    target_layer_ids: tuple[int, ...]
    markov_rank: int
    num_layers: int
    hidden_size: int
    vocab_size: int
    draft_vocab_size: int

    @staticmethod
    def from_hf(raw: dict[str, Any]) -> DSparkSettings:
        text = raw.get("text_config", raw)
        block = int(text.get("dspark_block_size", 0))
        stages = int(text.get("n_mtp_layers", text.get("num_nextn_predict_layers",
                      text.get("dspark_num_mtp_layers", 0))))
        target_layers = tuple(int(i) for i in text.get("dspark_target_layer_ids", ()))
        if block < 1 or stages < 1 or not target_layers:
            raise ValueError("DSpark needs dspark_block_size, a draft-layer count and dspark_target_layer_ids")
        main_layers = int(text["num_hidden_layers"])
        if len(set(target_layers)) != len(target_layers) or any(i < 0 or i >= main_layers for i in target_layers):
            raise ValueError("dspark_target_layer_ids must name distinct target backbone layers")
        vocab = int(text["vocab_size"])
        noise_id = next((text[key] for key in ("mask_token_id", "dspark_noise_token_id", "pard_token", "ptd_token_id")
                         if text.get(key) is not None), None)
        if noise_id is None:
            raise ValueError("DSpark needs a mask or noise token id")
        noise = int(noise_id)
        rank = int(text["dspark_markov_rank"])
        draft_vocab = int(text.get("draft_vocab_size") or vocab)
        if noise < 0 or noise >= vocab or rank < 1 or not 0 < draft_vocab <= vocab:
            raise ValueError("invalid DSpark noise token or Markov rank")
        ratios = text.get("compress_ratios", ())
        if len(ratios) < main_layers + stages or any(ratios[main_layers + i] != 0 for i in range(stages)):
            raise ValueError("DSpark draft layers need window-only entries in compress_ratios")
        return DSparkSettings(block, noise, target_layers, rank, stages, int(text["hidden_size"]), vocab, draft_vocab)

    def required_tensors(self) -> dict[str, tuple[int, ...]]:
        """Minimal identifying tensors and shapes, before any large weight allocation."""
        first, last = "mtp.0.", f"mtp.{self.num_layers - 1}."
        return {
            first + "main_proj.weight": (self.hidden_size, self.hidden_size * len(self.target_layer_ids)),
            first + "main_norm.weight": (self.hidden_size,),
            last + "norm.weight": (self.hidden_size,),
            last + "markov_head.embed.weight": (self.draft_vocab_size, self.markov_rank),
            last + "markov_head.head.weight": (self.draft_vocab_size, self.markov_rank),
            last + "confidence_head.proj.weight": (1, self.hidden_size + self.markov_rank),
            **{f"mtp.{stage}.attn_norm.weight": (self.hidden_size,) for stage in range(self.num_layers)},
            **{f"mtp.{stage}.ffn_norm.weight": (self.hidden_size,) for stage in range(self.num_layers)},
        }

    def draft_config(self, raw: dict[str, Any]) -> DSConfig:
        """Describe the draft's three (or checkpoint-defined) window-only blocks.

        The backbone and draft share attention and mHC dimensions, but the draft
        has its own layer count and routed-expert topology. Its layer indices
        start at zero in the runtime; the checkpoint stores them under ``mtp``.
        """
        text = raw.get("text_config", raw)
        if DSparkSettings.from_hf(raw) != self:
            raise ValueError("DSpark settings do not match the draft config")
        draft = {**text, "num_hidden_layers": self.num_layers,
                 "n_routed_experts": text.get("dspark_n_routed_experts") or text["n_routed_experts"],
                 "num_experts_per_tok": text.get("dspark_num_experts_per_tok") or text["num_experts_per_tok"],
                 "compress_ratios": [0] * self.num_layers, "kv_source_layer_ids": [],
                 "index_source_layer_ids": [], "candidate_source_layer_id": -1,
                 "engram_layer_ids": [], "engram_num_embeddings": []}
        config = DSConfig.from_hf(draft)
        config.check()
        return config


def check_checkpoint(path: Path, settings: DSparkSettings) -> list[str]:
    """Inspect safetensors headers only; report absent or mismatched draft tensors."""
    files = sorted(path.glob("*.safetensors"))
    if not files:
        return [f"{path}: no safetensors checkpoint shards"]
    expected = settings.required_tensors()
    found: dict[str, tuple[int, ...]] = {}
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as shard:
            for name in shard.keys():
                normalized = name.removeprefix("model.")
                if normalized in expected:
                    found[normalized] = tuple(shard.get_slice(name).get_shape())
    issues = []
    for name, shape in expected.items():
        if name not in found:
            issues.append(f"missing {name}")
        elif found[name] != shape:
            issues.append(f"{name}: checkpoint shape {found[name]}, expected {shape}")
    return issues
