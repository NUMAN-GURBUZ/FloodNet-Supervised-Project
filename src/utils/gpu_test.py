"""RTX 3050 (4 GB) için CUDA / PyTorch işlevsellik ve kapasite testi.

Eğitim BAŞLATMAZ; yalnızca segmentasyon eğitimine benzer bir yükte GPU'nun çalıştığını,
AMP (fp16) desteğini ve 4 GB VRAM'e hangi batch/çözünürlüğün sığdığını ölçer.

Kullanım:  python -m src.utils.gpu_test
Çıktı:     reports/gpu_test.json
"""
from __future__ import annotations

import json
import sys
import time

import torch
import torch.nn as nn

from src.config import REPORTS_DIR


class TinySegNet(nn.Module):
    """Sadece bellek/hız ölçümü için küçük encoder-decoder (gerçek model DEĞİL)."""

    def __init__(self, n_classes: int = 10):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.enc = nn.Sequential(block(3, 32), nn.MaxPool2d(2), block(32, 64), nn.MaxPool2d(2), block(64, 128))
        self.dec = nn.Sequential(nn.Upsample(scale_factor=4, mode="bilinear"), block(128, 64),
                                 nn.Conv2d(64, n_classes, 1))

    def forward(self, x):
        return self.dec(self.enc(x))


def train_step_test(batch: int, size: int, amp: bool) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = TinySegNet().cuda()
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    x = torch.randn(batch, 3, size, size, device="cuda")
    y = torch.randint(0, 10, (batch, size, size), device="cuda")
    try:
        losses = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = nn.functional.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        torch.cuda.synchronize()
        return {"batch": batch, "size": size, "amp": amp, "ok": True,
                "sec_per_step": round((time.perf_counter() - t0) / 5, 4),
                "peak_mem_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                "loss_decreased": losses[-1] < losses[0]}
    except torch.OutOfMemoryError:
        return {"batch": batch, "size": size, "amp": amp, "ok": False, "error": "OOM"}
    finally:
        del model, opt, x, y
        torch.cuda.empty_cache()


def main() -> int:
    rep = {"torch": torch.__version__, "cuda_build": torch.version.cuda,
           "cuda_available": torch.cuda.is_available()}
    if not rep["cuda_available"]:
        print(json.dumps(rep, indent=2))
        print("CUDA KULLANILAMIYOR")
        return 1
    p = torch.cuda.get_device_properties(0)
    rep.update(device=p.name, total_mem_mib=p.total_memory // 2**20, capability=f"{p.major}.{p.minor}",
               cudnn=torch.backends.cudnn.version(), bf16_supported=torch.cuda.is_bf16_supported())
    # Doğruluk: CPU ve GPU sonuçları uyumlu mu?
    a, b = torch.randn(1024, 1024), torch.randn(1024, 1024)
    rep["matmul_cpu_gpu_close"] = bool(torch.allclose(a @ b, (a.cuda() @ b.cuda()).cpu(), rtol=1e-3, atol=1e-2))
    conv = nn.Conv2d(3, 8, 3).eval()
    xi = torch.randn(1, 3, 64, 64)
    rep["conv_cpu_gpu_close"] = bool(torch.allclose(conv(xi), conv.cuda()(xi.cuda()).cpu(), atol=1e-4))
    # Hız: fp32 / fp16 matmul TFLOPS
    for dt in (torch.float32, torch.float16):
        m = torch.randn(4096, 4096, device="cuda", dtype=dt)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(10):
            m @ m
        torch.cuda.synchronize()
        rep[f"tflops_{str(dt).split('.')[-1]}"] = round(10 * 2 * 4096**3 / (time.perf_counter() - t0) / 1e12, 2)
        del m
    rep["train_step_tests"] = [train_step_test(b, s, amp) for s, b, amp in
                               [(512, 4, False), (512, 4, True), (512, 8, True), (768, 4, True), (1024, 2, True)]]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "gpu_test.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
