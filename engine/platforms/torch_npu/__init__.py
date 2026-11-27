"""Eager TorchNPU platform. Graph capture is deliberately a separate platform.

TorchNPU registration is delayed until a process selects this platform, so CPU
and CUDA environments can import the engine without installing torch_npu.
"""

from __future__ import annotations

import importlib
from typing import Any

import torch

from platforms.base import DeviceInfo, Platform, PlatformInfo
from platforms.torch_eager import TorchEagerPlatform, TorchStream


class TorchNpuPlatform(TorchEagerPlatform):
    def __init__(self) -> None:
        self._torch_npu = importlib.import_module("torch_npu")
        self._npu: Any = getattr(torch, "npu")
        if not self._npu.is_available():
            raise RuntimeError("torch_npu was asked for an NPU, but torch sees no NPU device")
        super().__init__()

    def _probe(self) -> list[DeviceInfo]:
        out: list[DeviceInfo] = []
        for i in range(self._npu.device_count()):
            props = self._npu.get_device_properties(i)
            out.append(DeviceInfo(i, props.name, props.total_memory, ["npu"]))
        return out

    def _device(self, device: int) -> torch.device:
        if not 0 <= device < len(self._devices):
            raise ValueError(f"no device {device}")
        return torch.device("npu", device)

    def stream(self, device: int) -> TorchStream:
        self._device(device)
        return TorchStream(device, self._npu.current_stream(device))

    def synchronize(self, device: int) -> None:
        self._device(device)
        self._npu.synchronize(device)

    def info(self) -> PlatformInfo:
        return PlatformInfo("torch_npu", {"torch": torch.__version__,
                                          "torch_npu": self._torch_npu.__version__, "device": "npu"})


_: type[Platform] = TorchNpuPlatform
