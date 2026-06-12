#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


RUN_ROOT = Path(__file__).resolve().parents[1]
WAFT_ROOT = RUN_ROOT / "code" / "WAFT_official_runtime"
sys.path.insert(0, str(WAFT_ROOT))

from config.parser import json_to_args  # noqa: E402
from inference_tools import InferenceWrapper  # noqa: E402
from model import fetch_model  # noqa: E402


COMBOS = {
    "waft_twins_a2_zero_shot": {
        "requested_name": "waft_twins_a2-zero_shot-f81e2579.ckpt",
        "cfg": "config/a2/twins/chairs-things.json",
        "ckpt": "weights/a2_zip_structured/waftv2-ckpts/twins/zero-shot.pth",
        "feature_encoder": "twins",
        "training_route": "zero-shot",
    },
    "waft_dav2_a2_zero_shot": {
        "requested_name": "waft_dav2_a2-zero_shot-4d51a008.ckpt",
        "cfg": "config/a2/dav2/chairs-things.json",
        "ckpt": "weights/a2_zip_structured/waftv2-ckpts/dav2/zero-shot.pth",
        "feature_encoder": "dav2",
        "training_route": "zero-shot",
    },
    "waft_dav2_a2_spring": {
        "requested_name": "waft_dav2_a2-spring-04a4560e.ckpt",
        "cfg": "config/a2/dav2/tar-c-t-spring-540p.json",
        "ckpt": "weights/a2_zip_structured/waftv2-ckpts/dav2/spring.pth",
        "feature_encoder": "dav2",
        "training_route": "spring",
    },
    "waft_dinov3_a2_zero_shot": {
        "requested_name": "waft_dinov3_a2-zero_shot-834176f4.ckpt",
        "cfg": "config/a2/dinov3/chairs-things.json",
        "ckpt": "weights/a2_zip_structured/waftv2-ckpts/dinov3/zero-shot.pth",
        "feature_encoder": "dinov3",
        "training_route": "zero-shot",
    },
    "waft_dinov3_a2_spring": {
        "requested_name": "waft_dinov3_a2-spring-adb46820.ckpt",
        "cfg": "config/a2/dinov3/tar-c-t-spring-540p.json",
        "ckpt": "weights/a2_zip_structured/waftv2-ckpts/dinov3/spring.pth",
        "feature_encoder": "dinov3",
        "training_route": "spring",
    },
}


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(image).permute(2, 0, 1).float()
    return tensor[None].to(device)


def write_npy_exact_path(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        np.save(handle, array)


def compute_forward_occlusion(forward_flow: np.ndarray, backward_flow: np.ndarray) -> np.ndarray:
    height, width = forward_flow.shape[:2]
    x0, y0 = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    map_x = x0 + forward_flow[..., 0].astype(np.float32)
    map_y = y0 + forward_flow[..., 1].astype(np.float32)

    backward_x = cv2.remap(
        backward_flow[..., 0].astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    backward_y = cv2.remap(
        backward_flow[..., 1].astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    out_of_bounds = (
        (map_x < 0) | (map_x > width - 1) | (map_y < 0) | (map_y > height - 1)
    )
    fb_error_sq = (
        (forward_flow[..., 0] + backward_x) ** 2
        + (forward_flow[..., 1] + backward_y) ** 2
    )
    flow_mag_sq = (
        forward_flow[..., 0] ** 2
        + forward_flow[..., 1] ** 2
        + backward_x ** 2
        + backward_y ** 2
    )
    inconsistent = fb_error_sq > (0.01 * flow_mag_sq + 0.5)
    occlusion = np.logical_or(out_of_bounds, inconsistent).astype(np.uint8)
    return occlusion[None, ..., None]


def load_waft_model(
    combo: str,
    device: torch.device,
    strict_checkpoint: bool,
) -> tuple[InferenceWrapper, Any, dict[str, Any]]:
    if combo not in COMBOS:
        raise ValueError(f"Unknown combo {combo}. Expected one of {sorted(COMBOS)}")
    spec = COMBOS[combo]
    cfg_path = WAFT_ROOT / spec["cfg"]
    ckpt_path = RUN_ROOT / spec["ckpt"]
    if not cfg_path.is_file():
        raise FileNotFoundError(cfg_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)

    args = json_to_args(str(cfg_path))
    if args.algorithm != "waft-a2":
        raise ValueError(f"{combo}: expected algorithm=waft-a2, got {args.algorithm}")
    if args.feature_encoder != spec["feature_encoder"]:
        raise ValueError(
            f"{combo}: expected feature_encoder={spec['feature_encoder']}, got {args.feature_encoder}"
        )

    model = fetch_model(args)
    state = torch.load(str(ckpt_path), map_location="cpu")
    load_result = model.load_state_dict(state, strict=False)
    missing = list(load_result.missing_keys)
    unexpected = list(load_result.unexpected_keys)
    if strict_checkpoint and (missing or unexpected):
        raise RuntimeError(
            f"{combo} checkpoint did not exactly cover model: "
            f"missing={missing[:20]} unexpected={unexpected[:20]}"
        )
    model.to(device)
    model.eval()
    wrapper = InferenceWrapper(
        model,
        scale=args.scale,
        train_size=args.image_size,
        pad_to_train_size=False,
        tiling=False,
    )
    meta = {
        **spec,
        "cfg_path": str(cfg_path),
        "ckpt_path": str(ckpt_path),
        "config_name": args.name,
        "config_dataset": args.dataset,
        "config_image_size": list(args.image_size),
        "config_scale": args.scale,
        "algorithm": args.algorithm,
        "feature_encoder": args.feature_encoder,
        "missing_count": len(missing),
        "unexpected_count": len(unexpected),
    }
    return wrapper, args, meta


@torch.no_grad()
def predict_flow(
    model: InferenceWrapper,
    image1_path: Path,
    image2_path: Path,
    device: torch.device,
) -> np.ndarray:
    image1 = load_image(image1_path, device)
    image2 = load_image(image2_path, device)
    output = model.calc_flow(image1, image2)
    flow = output["flow"][-1][0].permute(1, 2, 0).detach().cpu().numpy()
    return flow.astype(np.float32)


def iter_pairs(image_root: Path):
    for sequence_dir in sorted(p for p in image_root.iterdir() if p.is_dir()):
        frames = sorted(sequence_dir.glob("*.png"))
        for prev_path, curr_path in zip(frames[:-1], frames[1:]):
            yield sequence_dir.name, prev_path, curr_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--combo", required=True, choices=sorted(COMBOS))
    parser.add_argument(
        "--image-root",
        default=(
            "/home/liurufei/kitti_step_tfrecord_evidence_20260515_054634/"
            "KITTI-STEP/images/val"
        ),
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--strict-checkpoint", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")

    image_root = Path(args.image_root)
    output_root = Path(args.output_root)
    if not image_root.is_dir():
        raise FileNotFoundError(image_root)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, waft_args, meta = load_waft_model(args.combo, device, args.strict_checkpoint)

    all_pairs = list(iter_pairs(image_root))
    if args.max_pairs > 0:
        all_pairs = all_pairs[: args.max_pairs]
    shard_pairs = [
        item for index, item in enumerate(all_pairs) if index % args.num_shards == args.shard_index
    ]

    print(json.dumps({
        "event": "tracknet_waft_flow_start",
        "combo": args.combo,
        "device": str(device),
        "strict_checkpoint": args.strict_checkpoint,
        "num_pairs_total": len(all_pairs),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "num_pairs_this_shard": len(shard_pairs),
        "output_root": str(output_root),
        **meta,
    }, ensure_ascii=True, sort_keys=True), flush=True)

    start = time.time()
    processed = 0
    for local_index, (sequence, prev_path, curr_path) in enumerate(shard_pairs, start=1):
        frame_id = int(prev_path.stem)
        flow_path = output_root / sequence / f"{frame_id:06d}.flow_forward"
        occ_path = output_root / sequence / f"{frame_id:06d}.occ_forward"
        if flow_path.is_file() and occ_path.is_file():
            if local_index == 1 or local_index % 100 == 0 or local_index == len(shard_pairs):
                print(f"skip_existing {local_index}/{len(shard_pairs)} {sequence}/{prev_path.name}", flush=True)
            continue

        forward_flow = predict_flow(model, prev_path, curr_path, device)
        backward_flow = predict_flow(model, curr_path, prev_path, device)
        occlusion = compute_forward_occlusion(forward_flow, backward_flow)

        write_npy_exact_path(flow_path, forward_flow)
        write_npy_exact_path(occ_path, occlusion)
        processed += 1

        if local_index == 1 or local_index % 20 == 0 or local_index == len(shard_pairs):
            elapsed = max(time.time() - start, 1e-6)
            rate = processed / elapsed if processed else 0.0
            remaining = len(shard_pairs) - local_index
            eta_min = remaining / rate / 60.0 if rate > 0 else float("inf")
            print(
                f"done {local_index}/{len(shard_pairs)} combo={args.combo} sequence={sequence} "
                f"pair={prev_path.name}->{curr_path.name} "
                f"flow_shape={forward_flow.shape} occ_shape={occlusion.shape} "
                f"processed_rate={rate:.4f} pair_per_sec eta_min={eta_min:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
