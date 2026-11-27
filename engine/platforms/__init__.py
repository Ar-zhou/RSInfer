"""Platforms (doc/specs/platform.md). A topology role names the one its processes run on."""

PLATFORMS = ("fake", "torch_eager", "torch_npu", "cuda_graph")
"""``fake``: CI's platform for the engine's mechanisms, no tensors. ``torch_eager``: real tensors
on CPU or CUDA, no graphs. ``torch_npu``: eager TorchNPU. ``cuda_graph``: CUDA tensors and graphs."""
