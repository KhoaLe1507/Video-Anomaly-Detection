"""Evaluate a checkpoint: validation (threshold selection) -> official test split (once).
  python -m src.evaluate --ckpt outputs/r2plus1d_scratch/checkpoints/best.pth
  torchrun --standalone --nproc_per_node=2 -m src.evaluate --ckpt ...        (DDP, no duplicate predictions)
"""
import argparse, os
import torch
import torch.distributed as dist
import yaml

from .data import DoTAWindows, load_index, make_splits
from .engine import final_evaluation
from .model import build_model
from .utils import setup_logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default=None, help="suffix for prediction/metric files (default: checkpoint name)")
    ap.add_argument("--test", action="store_true", help="score the test split even if the run config says eval.test: false")
    a = ap.parse_args()
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
    local = int(os.environ.get("LOCAL_RANK", 0)); torch.cuda.set_device(local); dev = torch.device("cuda", local)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    assert ck.get("origin") == "scratch_run", "only checkpoints produced by this scratch pipeline are accepted"
    cfg = ck["config"]; D = cfg["data"]; out = cfg["output_dir"]
    log = setup_logger(os.path.join(out, "logs", "evaluate.log"), dist.get_rank() if ddp else 0)
    model = build_model(cfg["model"]["num_classes"]).to(dev).to(memory_format=torch.channels_last_3d)
    model.load_state_dict(ck["model"])
    index = load_index(D["cache_dir"]); splits = make_splits(index, D["official_dir"], D["val_fraction"], cfg["train"]["seed"])
    common = dict(index=index, cache_dir=D["cache_dir"], num_frames=D["num_frames"], stride=D["frame_stride"], input_size=D["input_size"])
    tag = a.tag or os.path.splitext(os.path.basename(a.ckpt))[0]
    log.info(f"evaluating {a.ckpt} (epoch {ck['epoch']}, best val AUC {ck['best_val_auc']:.4f}) tag={tag}")
    final_evaluation(model, DoTAWindows(videos=splits["val"], **common), DoTAWindows(videos=splits["test"], **common),
                     index, cfg, out, dev, log, tag=tag, run_test=a.test or cfg["eval"].get("test", True))
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
