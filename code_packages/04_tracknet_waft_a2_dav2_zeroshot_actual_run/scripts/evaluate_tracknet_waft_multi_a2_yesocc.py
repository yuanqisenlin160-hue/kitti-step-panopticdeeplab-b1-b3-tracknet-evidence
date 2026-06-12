#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorflow as tf

from deeplab2.data import dataset
from deeplab2.evaluation import segmentation_and_tracking_quality_kitti_step_19class_audit as stq
from deeplab2.tracker.iou_tracker import IoUTracker, read_numpy_tensor, read_panoptic_image_3ch


LABEL_DIVISOR = 10000
OFFSET = 256 * 256 * 256
FLOW_EXT = ".flow_forward"
OCCLUSION_EXT = ".occ_forward"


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


def read_flow_and_occlusion(flow_sequence_folder: Path, frame_id: int):
    if frame_id == 0:
        return None, None, None, None
    flow_path = flow_sequence_folder / f"{frame_id - 1:06d}{FLOW_EXT}"
    occlusion_path = flow_sequence_folder / f"{frame_id - 1:06d}{OCCLUSION_EXT}"
    if not flow_path.is_file():
        raise FileNotFoundError(flow_path)
    if not occlusion_path.is_file():
        raise FileNotFoundError(occlusion_path)
    flow = read_numpy_tensor(str(flow_path))
    occlusion = read_numpy_tensor(str(occlusion_path))[0, ..., 0]
    return flow, occlusion, str(flow_path), str(occlusion_path)


def align_flow_and_occlusion_to_prediction(
    flow: np.ndarray,
    occlusion: np.ndarray,
    prediction_shape: tuple[int, int],
    policy: str,
) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
    target_height, target_width = prediction_shape
    source_height, source_width = flow.shape[:2]
    if (source_height, source_width) == (target_height, target_width):
        return flow, occlusion, False, {
            "source_height": source_height,
            "source_width": source_width,
            "target_height": target_height,
            "target_width": target_width,
        }
    if policy != "resize_to_prediction":
        raise ValueError(
            "Flow/occlusion shape does not match prediction shape: "
            f"flow={flow.shape[:2]} occlusion={occlusion.shape[:2]} "
            f"prediction={(target_height, target_width)}"
        )

    aligned_flow = cv2.resize(
        flow,
        (target_width, target_height),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)
    aligned_flow[..., 0] *= target_width / source_width
    aligned_flow[..., 1] *= target_height / source_height
    aligned_occlusion = cv2.resize(
        occlusion.astype(np.uint8),
        (target_width, target_height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(occlusion.dtype)
    return aligned_flow, aligned_occlusion, True, {
        "source_height": source_height,
        "source_width": source_width,
        "target_height": target_height,
        "target_width": target_width,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--combo", required=True)
    parser.add_argument("--requested-weight-name", required=True)
    parser.add_argument("--feature-encoder", required=True)
    parser.add_argument("--training-route", required=True)
    parser.add_argument("--checkpoint-step", required=True, type=int)
    parser.add_argument("--gt-root", required=True)
    parser.add_argument("--pred-root", required=True)
    parser.add_argument("--flow-root", required=True)
    parser.add_argument("--tracked-output-root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-tsv", required=True)
    parser.add_argument("--dataset", default="kitti_step")
    parser.add_argument("--flow-shape-policy", default="resize_to_prediction", choices=["fail", "resize_to_prediction"])
    args = parser.parse_args()

    gt_root = Path(args.gt_root)
    pred_root = Path(args.pred_root)
    flow_root = Path(args.flow_root)
    tracked_root = Path(args.tracked_output_root)
    output_json = Path(args.output_json)
    output_tsv = Path(args.output_tsv)

    info = dataset.MAP_NAME_TO_DATASET_INFO[args.dataset]
    if info.num_classes != 19 or info.ignore_label != 255:
        raise ValueError("TrackNet KITTI-STEP audit expects num_classes=19 and ignore_label=255")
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
    flow_shape_adjustments = 0
    first_flow_shape_adjustment = None
    missing_predictions = []

    for gt_sequence_folder in sorted(p for p in gt_root.iterdir() if p.is_dir()):
        tracker.reset_states()
        sequence = gt_sequence_folder.name
        pred_sequence_folder = pred_root / sequence
        flow_sequence_folder = flow_root / sequence
        if not pred_sequence_folder.is_dir():
            missing_predictions.append(str(pred_sequence_folder))
            continue
        if not flow_sequence_folder.is_dir():
            raise FileNotFoundError(flow_sequence_folder)

        frame_count = 0
        first_flow_path = None
        last_flow_path = None
        for gt_frame_path in sorted(gt_sequence_folder.glob("*.png")):
            frame_id = int(gt_frame_path.stem)
            pred_frame_path = pred_sequence_folder / gt_frame_path.name
            if not pred_frame_path.is_file():
                missing_predictions.append(str(pred_frame_path))
                continue
            gt_frame = read_panoptic_image_3ch(str(gt_frame_path), LABEL_DIVISOR)
            pred_frame = read_panoptic_image_3ch(str(pred_frame_path), LABEL_DIVISOR)
            flow, occlusion, flow_path, occlusion_path = read_flow_and_occlusion(
                flow_sequence_folder, frame_id
            )
            if flow_path is not None:
                flow_files_used += 1
                occlusion_files_used += 1
                first_flow_path = first_flow_path or flow_path
                last_flow_path = flow_path
                flow, occlusion, adjusted, adjustment = align_flow_and_occlusion_to_prediction(
                    flow,
                    occlusion,
                    pred_frame.shape[:2],
                    args.flow_shape_policy,
                )
                if adjusted:
                    flow_shape_adjustments += 1
                    if first_flow_shape_adjustment is None:
                        first_flow_shape_adjustment = {
                            "sequence_id": sequence,
                            "frame_id": frame_id,
                            "flow_path": flow_path,
                            **adjustment,
                        }

            tracked_pred_frame = tracker.update(pred_frame, flow, occlusion)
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
            "first_flow_path": first_flow_path,
            "last_flow_path": last_flow_path,
        })
        total_frames += frame_count

    if missing_predictions:
        raise FileNotFoundError(
            "Missing prediction files or folders:\n" + "\n".join(missing_predictions[:20])
        )
    if total_frames == 0:
        raise RuntimeError("No frames were evaluated")

    result = to_jsonable(metric.result())
    result["combo"] = args.combo
    result["requested_weight_name"] = args.requested_weight_name
    result["feature_encoder"] = args.feature_encoder
    result["training_route"] = args.training_route
    result["checkpoint_step"] = args.checkpoint_step
    result["algorithm_name"] = "TrackNet"
    result["tracking_flow_source"] = "WAFT A2 yes-occlusion forward"
    result["occlusion_mode"] = "actual_forward_backward_consistency"
    result["flow_direction"] = "forward"
    result["flow_shape_policy"] = args.flow_shape_policy
    result["flow_shape_adjustments"] = flow_shape_adjustments
    result["first_flow_shape_adjustment"] = first_flow_shape_adjustment
    result["dataset"] = args.dataset
    result["thing_classes"] = list(thing_classes)
    result["gt_root"] = str(gt_root)
    result["pred_root"] = str(pred_root)
    result["flow_root"] = str(flow_root)
    result["tracked_output_root"] = str(tracked_root)
    result["total_frames_evaluated"] = total_frames
    result["flow_files_used"] = flow_files_used
    result["occlusion_files_used"] = occlusion_files_used
    result["sequence_summaries"] = sequence_summaries
    result["metric_logic"] = {
        "tracking": (
            "TrackNet uses Panoptic-DeepLab per-frame raw panoptic predictions, "
            "WAFT A2 optical flow for mask propagation, and "
            "DeepLab2 IoUTracker.update(pred_frame, flow, occlusion). "
            "This yes-occlusion-forward variant uses generated .occ_forward maps "
            "from forward-backward consistency."
        ),
        "SQ": "Fixed KITTI-STEP 19-class mean IoU after masking GT void/ignore; denominator=19, not 20.",
        "AQ": (
            "Same audit STQuality used for corrected local runs: AQ is the STQ "
            "association term over non-crowd thing tubes; GT void/ignore is masked "
            "before AQ tube area, prediction tube area, intersection, and denominator accounting."
        ),
        "STQ": "sqrt(AQ * SQ) from the same checkpoint/combo row.",
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(to_jsonable(result), indent=2, sort_keys=True), encoding="utf-8")

    with output_tsv.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "combo\trequested_weight_name\tfeature_encoder\ttraining_route\tcheckpoint_step\t"
            "STQ\tSQ\tAQ\tIoU\ttotal_frames_evaluated\tflow_files_used\t"
            "occlusion_files_used\tflow_shape_adjustments\tgt_root\tpred_root\t"
            "flow_root\ttracked_output_root\n"
        )
        handle.write(
            f"{args.combo}\t{args.requested_weight_name}\t{args.feature_encoder}\t"
            f"{args.training_route}\t{args.checkpoint_step}\t"
            f"{float(result['STQ']):.12g}\t{float(result['SQ']):.12g}\t"
            f"{float(result['AQ']):.12g}\t{float(result['IoU']):.12g}\t"
            f"{total_frames}\t{flow_files_used}\t{occlusion_files_used}\t"
            f"{flow_shape_adjustments}\t{gt_root}\t{pred_root}\t{flow_root}\t{tracked_root}\n"
        )


if __name__ == "__main__":
    main()
