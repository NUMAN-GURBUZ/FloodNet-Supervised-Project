"""Python / GPU / CUDA / PyTorch ortam kontrol aracı.

Kullanım:  python -m src.utils.check_env
Çıktı:     reports/environment_report.json
"""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from importlib import metadata

from src.config import REPORTS_DIR

PACKAGES = ["numpy", "pillow", "matplotlib", "tqdm", "torch", "torchvision",
            "segmentation-models-pytorch", "albumentations", "opencv-python"]


def package_versions() -> dict[str, str | None]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def nvidia_info() -> dict:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "reason": "nvidia-smi bulunamadı"}
    q = "name,memory.total,driver_version,compute_cap"
    try:
        res = subprocess.run([exe, f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True)
        header = subprocess.run([exe], capture_output=True, text=True, timeout=30).stdout
    except (subprocess.SubprocessError, OSError) as e:
        return {"available": False, "reason": str(e)}
    gpus = []
    for line in res.stdout.strip().splitlines():
        name, mem, drv, cc = [x.strip() for x in line.split(",")]
        gpus.append({"name": name, "memory_mib": int(mem), "driver": drv, "compute_capability": cc})
    cuda_line = next((l for l in header.splitlines() if "CUDA" in l), "")
    return {"available": True, "gpus": gpus, "smi_header": cuda_line.strip("| ").strip()}


def torch_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"installed": False}
    info = {"installed": True, "version": torch.__version__, "built_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available()}
    if info["cuda_available"]:
        info["device"] = torch.cuda.get_device_name(0)
        info["cudnn"] = torch.backends.cudnn.version()
        x = torch.randn(512, 512)
        ref = x @ x
        gpu = (x.cuda() @ x.cuda()).cpu()
        info["matmul_cpu_vs_gpu_close"] = bool(torch.allclose(ref, gpu, rtol=1e-3, atol=1e-2))
    return info


def main() -> int:
    report = {
        "python": sys.version.split()[0], "executable": sys.executable,
        "platform": platform.platform(), "packages": package_versions(),
        "nvidia": nvidia_info(), "torch": torch_info(),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "environment_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    t = report["torch"]
    if not t["installed"]:
        print("\nSONUÇ: PyTorch kurulu değil -> CUDA eğitimi henüz HAZIR DEĞİL.")
    elif not t["cuda_available"]:
        print("\nSONUÇ: PyTorch kurulu fakat CUDA kullanılamıyor (CPU sürümü olabilir).")
    else:
        print(f"\nSONUÇ: CUDA doğrulandı: {t['device']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
