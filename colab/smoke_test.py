"""GPU smoke test that needs no dataset: CUDA info, bf16 matmul throughput, and R(2+1)D-18
train-step throughput on synthetic clips with the training settings (8x112x112, bf16, channels_last_3d).

    python colab/smoke_test.py            # default batch 128 (= global batch of the reported 2-GPU run)
    python colab/smoke_test.py --bs 256
"""
import argparse, os, sys, time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import build_model, count_params  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--steps", type=int, default=30)
    a = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA not available"
    dev = torch.device("cuda")
    p = torch.cuda.get_device_properties(dev)
    print(f"torch {torch.__version__} | cuda {torch.version.cuda} | cudnn {torch.backends.cudnn.version()}")
    print(f"GPU: {p.name} | {p.total_memory / 2**30:.1f} GiB | SMs {p.multi_processor_count} | bf16 {torch.cuda.is_bf16_supported()}")

    # bf16 matmul throughput
    x = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    for _ in range(3):
        x @ x
    torch.cuda.synchronize(); t0 = time.time(); n = 20
    for _ in range(n):
        x @ x
    torch.cuda.synchronize()
    print(f"bf16 matmul: {2 * 8192**3 * n / (time.time() - t0) / 1e12:.0f} TFLOPS")
    del x

    # R(2+1)D-18 training step on synthetic data
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    model = build_model().to(dev).to(memory_format=torch.channels_last_3d)
    print(f"R(2+1)D-18 params: {count_params(model)[0]:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    xb = torch.randn(a.bs, 3, a.frames, a.size, a.size, device=dev).contiguous(memory_format=torch.channels_last_3d)
    yb = torch.randint(0, 2, (a.bs,), device=dev)
    torch.cuda.reset_peak_memory_stats(dev)
    warm = 5
    for s in range(warm + a.steps):
        if s == warm:
            torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = nn.functional.cross_entropy(model(xb).float(), yb)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    torch.cuda.synchronize(); dt = (time.time() - t0) / a.steps
    print(f"train step bs={a.bs} T={a.frames} S={a.size}: {dt * 1000:.0f} ms/step, {a.bs / dt:.0f} clips/s, "
          f"peak {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB, loss {loss.item():.3f}")
    print("SMOKE TEST OK")


if __name__ == "__main__":
    main()
