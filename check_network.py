"""Check requested model sizes on the selected CPU/GPU without patient data."""

import argparse

import torch

from fluorescence.model import EXPERIMENTS, FluorescenceUNet, segmentation_loss
from fluorescence.runtime import environment, get_device, seed_everything, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="E2")
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or any(size < 16 for size in args.sizes):
        parser.error("batch-size >=1 and sizes >=16 required")
    device = get_device(args.device)
    torch.set_num_threads(4)
    seed_everything(2022)
    checks = []
    for size in args.sizes:
        model = FluorescenceUNet(args.experiment).to(device)
        x = torch.rand(args.batch_size, 3, size, size, device=device)
        target = torch.zeros(args.batch_size, 1, size, size, device=device)
        target[0, :, size // 4:size // 2, size // 4:size // 2] = 1
        logits = model(x)
        loss = segmentation_loss(logits, target, torch.ones_like(target))
        loss.backward()
        if logits.shape != target.shape or not torch.isfinite(loss):
            raise AssertionError("Shape/non-finite loss failure")
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise AssertionError("Missing/non-finite gradients")
        checks.append(dict(size=size, batch_size=args.batch_size, output_shape=list(logits.shape),
                           parameters=sum(p.numel() for p in model.parameters()),
                           finite_forward_backward=True))
        print(f"PASS: {args.experiment} {device} {size}x{size} batch={args.batch_size}", flush=True)
        del model, x, target, logits, loss
    write_json(args.report, dict(experiment=args.experiment, environment=environment(device),
                                 checks=checks, synthetic_only=True))


if __name__ == "__main__":
    main()
