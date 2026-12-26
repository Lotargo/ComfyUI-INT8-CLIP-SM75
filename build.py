"""Build the SM75 W8A16 CUDA library for ComfyUI-INT8-CLIP-SM75."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def target_path() -> Path:
    return ROOT / ("w8a16_sm75.dll" if os.name == "nt" else "libw8a16_sm75.so")


def main() -> int:
    windows = os.name == "nt"
    if not windows and sys.platform != "linux":
        raise RuntimeError(f"Unsupported OS: {sys.platform} (requires Windows x64 or Linux x86_64)")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("CUDA Toolkit (nvcc) is required on PATH")
    if windows and not shutil.which("cl"):
        raise RuntimeError("MSVC compiler (cl.exe) not found; run from an x64 Visual Studio developer shell")

    source = ROOT / "cuda" / "w8a16_sm75.cu"
    if not source.is_file():
        raise FileNotFoundError(f"CUDA source not found: {source}")

    target = target_path()
    command = [nvcc, "-arch=sm_75", "-std=c++17", "-O3", "--shared"]
    command += ["-Xcompiler", "/MD"] if windows else ["-Xcompiler=-fPIC"]
    command += [str(source), "-o", str(target)]
    subprocess.run(command, check=True)
    print(f"Built {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
