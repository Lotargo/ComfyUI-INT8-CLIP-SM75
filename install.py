"""ComfyUI Manager install hook for ComfyUI-INT8-CLIP-SM75."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def expected_lib() -> Path:
    return ROOT / ("w8a16_sm75.dll" if os.name == "nt" else "libw8a16_sm75.so")


def check_environment() -> tuple[bool, list[str]]:
    issues: list[str] = []
    if os.name != "nt" and sys.platform != "linux":
        issues.append(f"Unsupported OS: {sys.platform} (requires Windows x64 or Linux x86_64)")
    try:
        import torch
        if not torch.cuda.is_available():
            issues.append("CUDA GPU is not available")
        elif torch.cuda.get_device_capability() != (7, 5):
            cap = torch.cuda.get_device_capability()
            issues.append(f"GPU compute capability {cap[0]}.{cap[1]} detected; kernels target SM75 (7.5)")
    except ImportError:
        issues.append("PyTorch is not installed in the active Python environment")

    if not shutil.which("nvcc"):
        issues.append("CUDA Toolkit (nvcc) not found on PATH")
    if os.name == "nt" and not shutil.which("cl"):
        issues.append("MSVC compiler (cl.exe) not found; run from an x64 Visual Studio Developer PowerShell")
    return len(issues) == 0, issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Inspect build status without modifying files")
    args = parser.parse_args()

    lib = expected_lib()
    if lib.is_file():
        print(f"[INT8-CLIP-SM75] {lib.name} is already present.")
        return 0

    ok, issues = check_environment()
    if args.check:
        print(f"[INT8-CLIP-SM75] Missing library: {lib.name}")
        if ok:
            print("[INT8-CLIP-SM75] Build prerequisites satisfied.")
        else:
            print("[INT8-CLIP-SM75] Build prerequisites missing:")
            for issue in issues:
                print(f"  - {issue}")
        return 0

    if not ok:
        print("[INT8-CLIP-SM75] Skipping optional CUDA build; fp16_only mode remains available.")
        for issue in issues:
            print(f"  - {issue}")
        print("[INT8-CLIP-SM75] Build manually later with: python build.py")
        return 0

    try:
        subprocess.run([sys.executable, str(ROOT / "build.py")], check=True)
    except (subprocess.CalledProcessError, RuntimeError, OSError) as err:
        print(f"[INT8-CLIP-SM75] Automatic build did not complete: {err}")
        print("[INT8-CLIP-SM75] Build manually later with: python build.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
