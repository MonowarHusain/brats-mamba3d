import time
import torch
from models.mc_mamba3d import MCMamba3D
from losses.topology_loss import AnatomyCoupledTopologyLoss


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MCMamba3D(in_channels=4, base_ch=24, d_state=8).to(device)
    criterion = AnatomyCoupledTopologyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Total Parameters: {total_params:.2f} M")

    x = torch.randn(1, 4, 96, 96, 96, device=device)
    label = torch.randint(0, 4, (1, 96, 96, 96), device=device)
    v = torch.tensor([[1.0, 0.0, 1.0, 1.0]], device=device)  # Simulate missing T1ce

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda"):
        seg_logits, et_logit = model(x, v)
        loss, parts = criterion(seg_logits, et_logit, label, x, v)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize()

    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"Forward + Backward Time (96^3): {elapsed:.3f} s")
    print(f"Peak Allocated VRAM: {peak_gb:.2f} GB (Budget: < 6.80 GB)")
    print(f"Loss breakdown: {parts}")


if __name__ == "__main__":
    main()