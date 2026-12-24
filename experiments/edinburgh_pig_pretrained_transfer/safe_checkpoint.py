"""Load only reviewed PyTorch and Ultralytics types through the restricted loader."""
from contextlib import contextmanager
import importlib
import pickletools
import zipfile

import torch

ALLOWED = {
    "ultralytics.nn.tasks": {"DetectionModel"},
    "ultralytics.nn.modules.conv": {"Conv", "Conv2d", "Concat", "DWConv"},
    "ultralytics.nn.modules.block": {"Bottleneck", "C2f", "SPPF", "DFL"},
    "ultralytics.nn.modules.head": {"Detect"},
    "torch.nn.modules.container": {"Sequential", "ModuleList"},
    "torch.nn.modules.batchnorm": {"BatchNorm2d"},
    "torch.nn.modules.activation": {"SiLU"},
    "torch.nn.modules.linear": {"Identity"},
    "torch.nn.modules.pooling": {"MaxPool2d"},
    "torch.nn.modules.upsampling": {"Upsample"},
    "torch.nn.modules.conv": {"Conv2d"},
    "torch": {"Size"},
    "collections": {"OrderedDict"},
    "builtins": {"set"},
}
SERIALIZATION = {"torch._utils _rebuild_tensor_v2", "torch._utils _rebuild_parameter",
                 "torch FloatStorage", "torch HalfStorage", "torch LongStorage"}


@contextmanager
def restricted_load(path):
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        data = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
        operations = list(pickletools.genops(archive.read(data)))
    if any(op.name in {"STACK_GLOBAL", "EXT1", "EXT2", "EXT4", "PERSID"} for op, _, _ in operations):
        raise ValueError("Unsupported checkpoint opcode")
    approved = []
    for qualified in sorted({value for op, value, _ in operations if op.name == "GLOBAL"}):
        if qualified in SERIALIZATION:
            continue
        module, name = qualified.split(" ")
        module = "builtins" if module == "__builtin__" else module
        if name not in ALLOWED.get(module, set()):
            raise ValueError(f"Unknown checkpoint global {qualified}")
        approved.append(getattr(importlib.import_module(module), name))
    original = torch.load

    def safe_load(*args, **kwargs):
        kwargs["weights_only"] = True
        return original(*args, **kwargs)

    with torch.serialization.safe_globals(approved):
        torch.load = safe_load
        try:
            yield
        finally:
            torch.load = original
