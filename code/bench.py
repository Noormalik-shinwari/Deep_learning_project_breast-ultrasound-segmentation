"""Quick CPU throughput benchmark: threads x memory format, base-16 Attn U-Net."""
import sys, time
sys.path.insert(0, "code")
import torch
from models import AttentionUNet

x = torch.randn(8, 1, 128, 128)
y = torch.randint(0, 2, (8, 1, 128, 128)).float()
for threads in (1, 2, 4):
    torch.set_num_threads(threads)
    for fmt_name, fmt in (("contig", torch.contiguous_format),
                          ("channels_last", torch.channels_last)):
        m = AttentionUNet(base=16).to(memory_format=fmt)
        xx = x.to(memory_format=fmt)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        # warmup
        for _ in range(1):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(xx), y)
            opt.zero_grad(); loss.backward(); opt.step()
        t0 = time.time()
        for _ in range(3):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(xx), y)
            opt.zero_grad(); loss.backward(); opt.step()
        dt = (time.time() - t0) / 3
        print(f"threads={threads} fmt={fmt_name}: {dt:.2f}s per batch of 8 "
              f"-> epoch(57 batches) ~{dt*57/60:.1f} min", flush=True)
