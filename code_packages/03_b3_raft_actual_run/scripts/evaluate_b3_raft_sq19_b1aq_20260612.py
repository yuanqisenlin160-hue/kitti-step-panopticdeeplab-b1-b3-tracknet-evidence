#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from deeplab2.data import dataset
from deeplab2.evaluation import segmentation_and_tracking_quality_kitti_step_19class_audit as stq
from deeplab2.tracker.iou_tracker import IoUTracker, read_panoptic_image_3ch


LABEL_DIVISOR = 10000
OFFSET = 256 * 256 * 256
COMBOS = {
    "raft_chairs_large": ("large", "raft-chairs.pth"),
    "raft_things_large": ("large", "raft-things.pth"),
    "raft_small_small": ("small", "raft-small.pth"),
}


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    return value


def save_tracked_panoptic_png(path: Path, panoptic: np.ndarray) -> None:
    semantic = panoptic // LABEL_DIVISOR
    instance = panoptic % LABEL_DIVISOR
    output = np.zeros((panoptic.shape[0], panoptic.shape[1], 3), dtype=np.uint8)
    output[..., 0] = semantic.astype(np.uint8)
    output[..., 1] = (instance // 256).astype(np.uint8)
    output[..., 2] = (instance % 256).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = tf.io.encode_png(tf.convert_to_tensor(output)).numpy()
    path.write_bytes(encoded)


def read_numpy_tensor(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        return np.load(handle)


def count_files(root: Path, suffix: str) -> int:
    if not root.is_dir():
        return 0
    return sum(1 for path in root.rglob(f"*{suffix}") if path.is_file())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--combo", required=True, choices=sorted(COMBOS))
    parser.add_argument("--gt-root", required=True)
    parser.add_argument("--pred-root", required=True)
    parser.add_argument("--flow-root", required=True)
    parser.add_argument("--tracked-output-root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-tsv", required=True)
    parser.add_argument("--dataset", default="kitti_step")
    args = parser.parse_args()

    model_kind, weight_name = COMBOS[args.combo]
    if weight_name in {"raft-sintel.pth", "raft-kitti.pth"}:
        raise RuntimeError(f"Forbidden RAFT weight: {weight_name}")
    if model_kind == "small" and weight_name != "raft-small.pth":
        raise RuntimeError(f"Illegal small RAFT combination: {weight_name}")
    if model_kind == "large" and weight_name not in {"raft-chairs.pth", "raft-things.pth"}:
        raise RuntimeError(f"Illegal large RAFT combination: {weight_name}")

    gt_root = Path(args.gt_root)
    pred_root = Path(args.pred_root)
    flow_root = Path(args.flow_root)
    tracked_root = Path(args.tracked_output_root)
    output_json = Path(args.output_json)
    output_tsv = Path(args.output_tsv)

    info = dataset.MAP_NAME_TO_DATASET_INFO[args.dataset]
    if info.num_classes != 19 or info.ignore_label != 255:
        raise ValueError("B3 audit expects KITTI-STEP num_classes=19 and ignore_label=255")
    thing_classes = tuple(info.class_has_instances_list)
    if thing_classes != (11, 13):
        raise ValueError(f"Unexpected KITTI-STEP thing classes: {thing_classes}")

    tracker = IoUTracker(thing_classes, LABEL_DIVISOR)
    metric = stq.STQuality(
        info.num_classes,
        thing_classes,
        info.ignore_label,
        LABEL_DIVISOR,
        OFFSET,
    )

    sequence_summaries = []
    total_frames = 0
    flow_files_used = 0
    occlusion_files_used = 0
    missing = []

    for gt_sequence_folder in sorted(p for p in gt_root.iterdir() if p.is_dir()):
        tracker.reset_states()
        sequence = gt_sequence_folder.name
        pred_sequence_folder = pred_root / sequence
        flow_sequence_folder = flow_root / sequence
        if not pred_sequence_folder.is_dir():
            missing.append(str(pred_sequence_folder))
            continue
        if not flow_sequence_folder.is_dir():
            missing.append(str(flow_sequence_folder))
            continue

        frame_count = 0
        for gt_frame_path in sorted(gt_sequence_folder.glob("*.png")):
            pred_frame_path = pred_sequence_folder / gt_frame_path.name
            if not pred_frame_path.is_file():
                missing.append(str(pred_frame_path))
                continue
            gt_frame = read_panoptic_image_3ch(str(gt_frame_path), LABEL_DIVISOR)
            pred_frame = read_panoptic_image_3ch(str(pred_frame_path), LABEL_DIVISOR)

            frame_id = int(gt_frame_path.stem)
            flow_path = flow_sequence_folder / f"{frame_id - 1:06d}.flow_forward"
            occlusion_path = flow_sequence_folder / f"{frame_id - 1:06d}.occ_forward"
            if flow_path.is_file() and occlusion_path.is_file():
                flow = read_numpy_tensor(flow_path)
                occlusion = read_numpy_tensor(occlusion_path)[0, ..., 0]
                flow_files_used += 1
                occlusion_files_used += 1
            else:
                first_frame = frame_count == 0
                if not first_frame:
                    missing.append(str(flow_path))
                    missing.append(str(occlusion_path))
                    continue
                flow = np.zeros(gt_frame.shape + (2,), dtype=np.float32)
                occlusion = np.zeros(gt_frame.shape, dtype=np.float32)

            tracked_pred = tracker.update(pred_frame, flow, occlusion)
            save_tracked_panoptic_png(
                tracked_root / sequence / gt_frame_path.name,
                tracked_pred,
            )
            metric.update_state(
                tf.convert_to_tensor(gt_frame),
                tf.convert_to_tensor(tracked_pred),
                sequence,
            )
            frame_count += 1

        sequence_summaries.append({"sequence_id": sequence, "frames_evaluated": frame_count})
        total_frames += frame_count

    if missing:
        raise FileNotFoundError("Missing B3 input files:\n" + "\n".join(missing[:30]))
    if total_frames != 2981:
        raise RuntimeError(f"Expected 2981 frames evaluated, got {total_frames}")
    if flow_files_used != 2972 or occlusion_files_used != 2972:
        raise RuntimeError(
            f"Expected 2972 flow/occlusion files used, got flow={flow_files_used} occ={occlusion_files_used}"
        )

    result = to_jsonable(metric.result())
    result.update(
        {
            "combo": args.combo,
            "model_kind": model_kind,
            "weight_name": weight_name,
            "dataset": args.dataset,
            "gt_root": str(gt_root),
            "pred_root": str(pred_root),
            "tracked_output_root": str(tracked_root),
            "flow_root": str(flow_root),
            "flow_files_available": count_files(flow_root, ".flow_forward"),
            "occlusion_files_available": count_files(flow_root, ".occ_forward"),
            "flow_files_used": flow_files_used,
            "occlusion_files_used": occlusion_files_used,
            "label_divisor": LABEL_DIVISOR,
            "thing_classes": list(thing_classes),
            "total_frames_evaluated": total_frames,
            "sequence_summaries": sequence_summaries,
            "metric_logic": {
                "tracking": "IoUTracker with RAFT flow: tracker.update(pred_frame, flow, occlusion).",
                "SQ": "KITTI-STEP fixed 19-class mean IoU after masking GT void/ignore; denominator=19, not 20.",
                "AQ": "STQ association term over non-crowd thing tubes; GT void/ignore masked before tube area/intersection/denominator accounting in this audit copy.",
                "STQ": "sqrt(AQ * SQ), same combo/checkpoint row.",
            },
        }
    )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    with output_tsv.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "combo\tmodel_kind\tweight_name\tSTQ\tSQ\tAQ\tIoU\t"
            "total_frames_evaluated\tflow_files_used\tocclusion_files_used\t"
            "gt_root\tpred_root\ttracked_output_root\tflow_root\n"
        )
        handle.write(
            f"{args.combo}\t{model_kind}\t{weight_name}\t"
            f"{float(result['STQ']):.12g}\t{float(result['SQ']):.12g}\t"
            f"{float(result['AQ']):.12g}\t{float(result['IoU']):.12g}\t"
            f"{total_frames}\t{flow_files_used}\t{occlusion_files_used}\t"
            f"{gt_root}\t{pred_root}\t{tracked_root}\t{flow_root}\n"
        )


if __name__ == "__main__":
    main()
