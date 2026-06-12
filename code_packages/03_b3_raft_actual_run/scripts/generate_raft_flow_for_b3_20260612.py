#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path("/home/liurufei/b3_raft_kitti_step_eval_20260612_074000")
RAFT_ROOT = ROOT / "code" / "RAFT"
WEIGHT_DIR = Path(
    "/home/liurufei/raft_official_weights_evidence_20260611_173707"
    "/extracted_weights/models"
)
sys.path.insert(0, str(RAFT_ROOT / "core"))

from raft import RAFT  # noqa: E402
from utils.utils import InputPadder  # noqa: E402


COMBOS = {
    "raft_chairs_large": {
        "model_kind": "large",
        "small": False,
        "weight": WEIGHT_DIR / "raft-chairs.pth",
    },
    "raft_things_large": {
        "model_kind": "large",
        "small": False,
        "weight": WEIGHT_DIR / "raft-things.pth",
    },
    "raft_small_small": {
        "model_kind": "small",
        "small": True,
        "weight": WEIGHT_DIR / "raft-small.pth",
    },
}
FORBIDDEN_WEIGHT_NAMES = {"raft-sintel.pth", "raft-kitti.pth"}


class RAFTArgs:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(image).permute(2, 0, 1).float()
    return image[None].to(device)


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
    fb_error_sq = (forward_flow[..., 0] + backward_x) ** 2 + (
        forward_flow[..., 1] + backward_y
    ) ** 2
    flow_mag_sq = (
        forward_flow[..., 0] ** 2
        + forward_flow[..., 1] ** 2
        + backward_x ** 2
        + backward_y ** 2
    )
    inconsistent = fb_error_sq > (0.01 * flow_mag_sq + 0.5)
    return np.logical_or(out_of_bounds, inconsistent).astype(np.uint8)[None, ..., None]


@torch.no_grad()
def predict_flow(
    model: torch.nn.Module,
    image1_path: Path,
    image2_path: Path,
    device: torch.device,
    iters: int,
) -> np.ndarray:
    image1 = load_image(image1_path, device)
    image2 = load_image(image2_path, device)
    padder = InputPadder(image1.shape, mode="kitti")
    image1, image2 = padder.pad(image1, image2)
    _, flow_up = model(image1, image2, iters=iters, test_mode=True)
    flow = padder.unpad(flow_up[0]).permute(1, 2, 0).detach().cpu().numpy()
    return flow.astype(np.float32)


def build_model(combo_name: str, device: torch.device) -> torch.nn.Module:
    combo = COMBOS[combo_name]
    weight = combo["weight"]
    if weight.name in FORBIDDEN_WEIGHT_NAMES:
        raise ValueError(f"Forbidden RAFT weight requested: {weight}")
    if combo["small"] and weight.name != "raft-small.pth":
        raise ValueError(f"Small RAFT must use raft-small.pth, got {weight.name}")
    if not combo["small"] and weight.name not in {"raft-chairs.pth", "raft-things.pth"}:
        raise ValueError(f"Large RAFT must use chairs/things weights, got {weight.name}")
    if not weight.is_file():
        raise FileNotFoundError(weight)

    args = RAFTArgs(small=combo["small"], mixed_precision=False, alternate_corr=False)
    model = torch.nn.DataParallel(RAFT(args))
    state = torch.load(str(weight), map_location="cpu")
    model.load_state_dict(state)
    model = model.module
    model.to(device)
    model.eval()
    return model


def iter_pairs(image_root: Path):
    for sequence_dir in sorted(p for p in image_root.iterdir() if p.is_dir()):
        frames = sorted(sequence_dir.glob("*.png"))
        for prev_path, curr_path in zip(frames[:-1], frames[1:]):
            yield sequence_dir.name, prev_path, curr_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--combo", required=True, choices=sorted(COMBOS))
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--iters", type=int, default=24)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-pairs", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    image_root = Path(args.image_root)
    output_root = Path(args.output_root)
    pairs = list(iter_pairs(image_root))
    if len(pairs) != 2972:
        raise RuntimeError(f"Expected 2972 KITTI-STEP val adjacent pairs, got {len(pairs)}")
    if args.max_pairs > 0:
        pairs = pairs[: args.max_pairs]

    model = build_model(args.combo, device)
    print(f"combo={args.combo}", flush=True)
    print(f"model_kind={COMBOS[args.combo]['model_kind']}", flush=True)
    print(f"weight={COMBOS[args.combo]['weight']}", flush=True)
    print(f"device={device}", flush=True)
    print(f"iters={args.iters}", flush=True)
    print(f"num_pairs={len(pairs)}", flush=True)
    print(f"output_root={output_root}", flush=True)

    for index, (sequence, prev_path, curr_path) in enumerate(pairs, start=1):
        frame_id = int(prev_path.stem)
        flow_path = output_root / sequence / f"{frame_id:06d}.flow_forward"
        occ_path = output_root / sequence / f"{frame_id:06d}.occ_forward"
        if flow_path.is_file() and occ_path.is_file():
            if index == 1 or index % 100 == 0 or index == len(pairs):
                print(f"skip_existing {index}/{len(pairs)} {sequence}/{prev_path.name}", flush=True)
            continue

        forward_flow = predict_flow(model, prev_path, curr_path, device, args.iters)
        backward_flow = predict_flow(model, curr_path, prev_path, device, args.iters)
        occlusion = compute_forward_occlusion(forward_flow, backward_flow)

        write_npy_exact_path(flow_path, forward_flow)
        write_npy_exact_path(occ_path, occlusion)

        if index == 1 or index % 20 == 0 or index == len(pairs):
            print(
                f"done {index}/{len(pairs)} sequence={sequence} "
                f"pair={prev_path.name}->{curr_path.name} "
                f"flow_shape={forward_flow.shape} occ_shape={occlusion.shape}",
                flush=True,
            )


if __name__ == "__main__":
    main()
