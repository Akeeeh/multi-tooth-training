"""Train/validate only. Test images and masks are never read by this entry point."""

import argparse
from pathlib import Path
import shutil
import time

import torch
from torch.utils.data import DataLoader

from fluorescence.data import FluorescenceDataset, file_sha256, read_manifest, validate_files
from fluorescence.model import FluorescenceUNet, segmentation_loss
from fluorescence.runtime import (atomic_checkpoint, environment, fingerprint, fresh_directory,
                                  get_device, load_checkpoint, load_config, seed_everything,
                                  seed_worker, write_csv, write_json)


def epoch_pass(model, loader, device, config, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y, valid in loader:
            x, y, valid = (item.to(device) for item in (x, y, valid))
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(x), y, valid, config["bce_weight"], config["dice_weight"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; inspect inputs and learning rate")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += loss.item() * x.shape[0]
            count += x.shape[0]
    return total / count


def train(config, manifest, output, device_name="auto", resume=None):
    manifest = Path(manifest).resolve()
    rows = read_manifest(manifest)
    development_rows = [row for row in rows if row["split"] in ("train", "val")]
    records = validate_files(manifest, development_rows)
    data_hash = fingerprint(records)
    device = get_device(device_name)
    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"])
    train_set = FluorescenceDataset(manifest, "train", config["input_size"],
                                   config["horizontal_flip"], rows)
    val_set = FluorescenceDataset(manifest, "val", config["input_size"], rows=rows)
    if not any(record["foreground_pixels"] > 0 for record in records if record["split"] == "train"):
        raise ValueError("Training set contains no target fluorescence; add reviewed positive labels")
    model = FluorescenceUNet(config["experiment"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    start, best, stale, history, best_checkpoint = 0, float("inf"), 0, [], None
    if resume:
        checkpoint = load_checkpoint(resume)
        old_config = checkpoint["config"]
        if any(config[key] != old_config[key] for key in config if key != "epochs"):
            raise ValueError("Resume allows only epochs to change; use original configuration")
        if checkpoint["data_fingerprint"] != data_hash:
            raise ValueError("Resume data/labels/splits changed; use a new training run")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start, best, stale = checkpoint["epoch"], checkpoint["best_val_loss"], checkpoint["stale"]
        history = checkpoint["history"]
        if config["epochs"] <= start:
            raise ValueError("epochs is the TOTAL number and must exceed the saved epoch")
        best_checkpoint = checkpoint if checkpoint["val_loss"] == best else load_checkpoint(
            Path(resume).resolve().parent / "best.pt")
        if best_checkpoint["data_fingerprint"] != data_hash or best_checkpoint["val_loss"] != best:
            raise ValueError("Matching best.pt is required when resuming last.pt")
    output = fresh_directory(output)
    write_json(output / "config.json", config)
    write_json(output / "environment.json", environment(device))
    write_json(output / "data_inventory.json", records)
    snapshot_rows = [{**row, "image": str((manifest.parent / row["image"]).resolve()),
                      "mask": str((manifest.parent / row["mask"]).resolve())} for row in rows]
    write_csv(output / "manifest.snapshot.csv", snapshot_rows)
    source_root = Path(__file__).resolve().parent
    source_paths = sorted((source_root / "fluorescence").glob("*.py")) + [Path(__file__).resolve()]
    write_json(output / "source_hashes.json", {str(p.relative_to(source_root)): file_sha256(p)
                                               for p in source_paths})
    shutil.copy2(__file__, output / "train.source.py")
    if best_checkpoint is not None:
        atomic_checkpoint(output / "best.pt", best_checkpoint)
    generator = torch.Generator()
    loader_options = dict(batch_size=config["batch_size"], num_workers=config["num_workers"],
                          pin_memory=device.type == "cuda", worker_init_fn=seed_worker)
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **loader_options)
    val_generator = torch.Generator()
    val_loader = DataLoader(val_set, shuffle=False, generator=val_generator, **loader_options)
    print(f"{config['experiment']} / {device} / parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    print(f"train={len(train_set)}, val={len(val_set)}; no test pixels read", flush=True)
    for epoch in range(start, config["epochs"]):
        # Epoch-specific seeds make an epoch-boundary resume reproducible on the same runtime.
        epoch_seed = config["seed"] + epoch
        seed_everything(epoch_seed)
        generator.manual_seed(epoch_seed)
        val_generator.manual_seed(epoch_seed)
        started = time.monotonic()
        used_lr = optimizer.param_groups[0]["lr"]
        train_loss = epoch_pass(model, train_loader, device, config, optimizer)
        val_loss = epoch_pass(model, val_loader, device, config)
        improved = val_loss < best
        if improved:
            best, stale = val_loss, 0
        else:
            stale += 1
            if stale >= config["lr_patience"]:
                for group in optimizer.param_groups:
                    group["lr"] = max(config["min_lr"], group["lr"] * config["lr_factor"])
                stale = 0
        history.append(dict(epoch=epoch + 1, train_loss=train_loss, val_loss=val_loss,
                            best_val_loss=best, learning_rate=used_lr,
                            next_learning_rate=optimizer.param_groups[0]["lr"],
                            seconds=time.monotonic() - started))
        payload = dict(format_version=1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                       epoch=epoch + 1, val_loss=val_loss, best_val_loss=best, stale=stale,
                       config=config, data_fingerprint=data_hash, data_inventory=records,
                       history=history, synthetic=all(r.get("dataset_kind") == "synthetic" for r in rows))
        if improved:
            atomic_checkpoint(output / "best.pt", payload)
        atomic_checkpoint(output / "last.pt", payload)
        write_csv(output / "history.csv", history)
        print(f"epoch={epoch + 1} train={train_loss:.6f} val={val_loss:.6f} lr={used_lr:.3g}"
              f"{' best' if improved else ''}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).parent / "configs/e0.json"))
    parser.add_argument("--manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", help="last.pt (with sibling best.pt) or best.pt; output must be new")
    parser.add_argument("--epochs", type=int, help="Total epoch count, including resumed epochs")
    parser.add_argument("--input-size", type=int)
    parser.add_argument("--smoke", action="store_true", help="Synthetic CPU workflow only, not real training")
    args = parser.parse_args()
    if args.smoke:
        if args.manifest or args.resume:
            parser.error("--smoke does not accept real data or resume")
        from smoke import run_smoke
        run_smoke(args.output)
        return
    if not args.manifest:
        parser.error("--manifest is required unless --smoke is used")
    config = load_config(args.config)
    for key in ("epochs", "input_size"):
        value = getattr(args, key)
        if value is not None:
            if value < (16 if key == "input_size" else 1):
                parser.error(f"Invalid --{key.replace('_', '-')}")
            config[key] = value
    train(config, args.manifest, args.output, args.device, args.resume)


if __name__ == "__main__":
    main()
