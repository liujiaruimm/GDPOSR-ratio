import sys
import types

# bitsandbytes 0.45.x imports triton.runtime.driver which doesn't exist in triton 2.0.0.
# We stub out the broken triton sub-modules so the rest of bitsandbytes loads fine.
# The triton-based quantization modules (SwitchBackLinear etc.) are not used in this project.

def _make_stub_module(name):
    mod = types.ModuleType(name)
    mod.__path__ = []
    sys.modules[name] = mod
    return mod

# Stub triton.runtime.driver
if "triton" not in sys.modules:
    import importlib
    try:
        importlib.import_module("triton")
    except ImportError:
        pass

try:
    import triton.runtime as _triton_runtime
    if not hasattr(_triton_runtime, "driver"):
        driver_stub = types.ModuleType("triton.runtime.driver")
        driver_stub.active = types.SimpleNamespace(
            utils=types.SimpleNamespace(
                get_device_properties=lambda device: {
                    "multiprocessor_count": 1,
                    "max_shared_mem": 49152,
                }
            )
        )
        _triton_runtime.driver = driver_stub
        sys.modules["triton.runtime.driver"] = driver_stub
except Exception:
    pass
