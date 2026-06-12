#!/usr/bin/env python3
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-root", required=True)
    parser.add_argument("--pred-root", required=True)
    parser.add_argument("--tracked-output-root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-tsv", required=True)
    parser.add_argument("--dataset", default="kitti_step")
    args = parser.parse_args()

    gt_root = Path(args.gt_root)
    pred_root = Path(args.pred_root)
    tracked_root = Path(args.tracked_output_root)
    output_json = Path(args.output_json)
    output_tsv = Path(args.output_tsv)

    if args.dataset not in dataset.MAP_NAME_TO_DATASET_INFO:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    dataset_info = dataset.MAP_NAME_TO_DATASET_INFO[args.dataset]
    if dataset_info.num_classes != 19 or dataset_info.ignore_label != 255:
        raise ValueError(
            "This B1 audit expects KITTI-STEP num_classes=19 and ignore_label=255."
        )

    thing_classes = dataset_info.class_has_instances_list
    tracker = IoUTracker(thing_classes, LABEL_DIVISOR)
    metric = stq.STQuality(
        dataset_info.num_classes,
        thing_classes,
        dataset_info.ignore_label,
        LABEL_DIVISOR,
        OFFSET,
    )

    sequence_summaries = []
    total_frames = 0
    missing_predictions = []

    for gt_sequence_folder in sorted(p for p in gt_root.iterdir() if p.is_dir()):
        tracker.reset_states()
        sequence = gt_sequence_folder.name
        pred_sequence_folder = pred_root / sequence
        if not pred_sequence_folder.is_dir():
            missing_predictions.append(str(pred_sequence_folder))
            continue

        frame_count = 0
        for gt_frame_path in sorted(gt_sequence_folder.glob("*.png")):
            pred_frame_path = pred_sequence_folder / gt_frame_path.name
            if not pred_frame_path.is_file():
                missing_predictions.append(str(pred_frame_path))
                continue
            gt_frame = read_panoptic_image_3ch(str(gt_frame_path), LABEL_DIVISOR)
            pred_frame = read_panoptic_image_3ch(str(pred_frame_path), LABEL_DIVISOR)
            tracked_pred_frame = tracker.update(pred_frame, None, None)
            save_tracked_panoptic_png(
                tracked_root / sequence / gt_frame_path.name,
                tracked_pred_frame,
            )
            metric.update_state(
                tf.convert_to_tensor(gt_frame),
                tf.convert_to_tensor(tracked_pred_frame),
                sequence,
            )
            frame_count += 1

        sequence_summaries.append({
            "sequence_id": sequence,
            "frames_evaluated": frame_count,
        })
        total_frames += frame_count

    if missing_predictions:
        raise FileNotFoundError(
            "Missing prediction files or folders:\n" + "\n".join(missing_predictions[:20])
        )
    if total_frames == 0:
        raise RuntimeError("No frames were evaluated.")

    result = to_jsonable(metric.result())
    result["dataset"] = args.dataset
    result["gt_root"] = str(gt_root)
    result["pred_root"] = str(pred_root)
    result["tracked_output_root"] = str(tracked_root)
    result["label_divisor"] = LABEL_DIVISOR
    result["optical_flow_used"] = False
    result["thing_classes"] = list(thing_classes)
    result["total_frames_evaluated"] = total_frames
    result["sequence_summaries"] = sequence_summaries
    result["metric_logic"] = {
        "SQ": "Fixed KITTI-STEP 19-class mean IoU after masking GT void/ignore; denominator=19.",
        "AQ": "STQ association term over non-crowd thing tubes after IoUTracker track-id assignment; GT void/ignore masked before tube area/intersection/denominator accounting.",
        "void_ignore": "KITTI-STEP void/ignore label 255 is not treated as a 20th semantic class.",
        "tracking": "IoUTracker without optical flow: tracker.update(pred_frame, None, None).",
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    with output_tsv.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("STQ\tSQ\tAQ\tIoU\ttotal_frames_evaluated\tgt_root\tpred_root\ttracked_output_root\n")
        handle.write(
            f"{float(result['STQ']):.12g}\t"
            f"{float(result['SQ']):.12g}\t"
            f"{float(result['AQ']):.12g}\t"
            f"{float(result['IoU']):.12g}\t"
            f"{total_frames}\t{gt_root}\t{pred_root}\t{tracked_root}\n"
        )


if __name__ == "__main__":
    main()
