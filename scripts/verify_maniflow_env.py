#!/usr/bin/env python3
"""Fail-fast verification for the UniVTAC ManiFlow RTX 5090 environment."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import sys


errors = []


def require(condition, message):
    if not condition:
        errors.append(message)


def import_required(name):
    try:
        return import_module(name)
    except Exception as exc:
        errors.append(f"cannot import {name}: {exc}")
        return None


require(sys.version_info[:2] == (3, 10), f"expected Python 3.10, got {sys.version.split()[0]}")

expected_versions = {
    "numpy": "1.26.4",
    "numba": "0.61.2",
    "llvmlite": "0.44.0",
    "zarr": "2.12.0",
    "numcodecs": "0.13.1",
    "hydra-core": "1.2.0",
    "diffusers": "0.27.2",
    "accelerate": "0.34.2",
    "transformers": "4.46.1",
    "huggingface-hub": "0.25.0",
}
for distribution, expected in expected_versions.items():
    try:
        installed = version(distribution)
    except PackageNotFoundError:
        errors.append(f"{distribution} is not installed")
        continue
    require(installed == expected, f"expected {distribution} {expected}, got {installed}")

try:
    lerobot_version = version("lerobot")
except PackageNotFoundError:
    lerobot_version = None
require(lerobot_version is None, f"lerobot {lerobot_version} is installed; use a separate environment")

torch = import_required("torch")
np = import_required("numpy")
numba = import_required("numba")
zarr = import_required("zarr")
import_required("hydra")
import_required("diffusers")
import_required("transformers")
import_required("wandb")

if torch is not None:
    require(torch.__version__.startswith("2.7.1"), f"expected torch 2.7.1, got {torch.__version__}")
    require(torch.version.cuda == "12.8", f"expected torch CUDA 12.8, got {torch.version.cuda}")
    require(torch.cuda.is_available(), "CUDA is not available")
    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability(0)
        require(capability == (12, 0), f"expected RTX 5090 capability (12, 0), got {capability}")
        require("sm_120" in torch.cuda.get_arch_list(), "torch build does not contain sm_120")
        matrix = torch.rand(256, 256, device="cuda")
        require(bool(torch.isfinite(matrix @ matrix).all()), "CUDA matrix test produced non-finite values")

if np is not None and numba is not None:
    @numba.njit
    def add_one(values):
        return values + 1

    result = add_one(np.arange(4, dtype=np.float32))
    require(bool(np.array_equal(result, np.arange(1, 5, dtype=np.float32))), "Numba JIT test failed")

if np is not None and zarr is not None:
    store = zarr.MemoryStore()
    root = zarr.group(store=store)
    root.create_dataset("roundtrip", data=np.arange(8, dtype=np.int32))
    require(bool(np.array_equal(root["roundtrip"][:], np.arange(8, dtype=np.int32))), "Zarr roundtrip failed")

policy_module = import_required("maniflow.policy.maniflow_pointcloud_policy")
pytorch3d_ops = import_required("pytorch3d.ops")
if torch is not None and pytorch3d_ops is not None and torch.cuda.is_available():
    points = torch.rand(2, 1024, 3, device="cuda")
    sampled, indices = pytorch3d_ops.sample_farthest_points(points, K=128)
    torch.cuda.synchronize()
    require(tuple(sampled.shape) == (2, 128, 3), f"unexpected FPS shape: {tuple(sampled.shape)}")
    require(tuple(indices.shape) == (2, 128), f"unexpected FPS index shape: {tuple(indices.shape)}")

if errors:
    print("ManiFlow environment FAILED:")
    for error in errors:
        print(f"  - {error}")
    raise SystemExit(1)

print("ManiFlow environment OK")
print(f"  package: {policy_module.__file__}")
print(f"  torch: {torch.__version__}, CUDA: {torch.version.cuda}")
print(f"  GPU: {torch.cuda.get_device_name(0)}, capability: {torch.cuda.get_device_capability(0)}")
