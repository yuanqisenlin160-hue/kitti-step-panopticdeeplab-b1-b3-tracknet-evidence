#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


RUN_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = RUN_ROOT / "results"
COMBO = "waft_dav2_a2_zero_shot"
STEPS = [26000, 27000, 28000, 29000, 30000]


def main() -> None:
    rows = []
    full = {}
    for step in STEPS:
        json_path = RESULTS_DIR / f"{COMBO}_ckpt_{step}_full_metrics.json"
        if not json_path.is_file():
            raise FileNotFoundError(json_path)
        data = json.loads(json_path.read_text(encoding="utf-8"))
        row = {
            "combo": COMBO,
            "requested_weight_name": data["requested_weight_name"],
            "feature_encoder": data["feature_encoder"],
            "training_route": data["training_route"],
            "checkpoint_step": step,
            "STQ": float(data["STQ"]),
            "SQ": float(data["SQ"]),
            "AQ": float(data["AQ"]),
            "IoU": float(data["IoU"]),
            "total_frames_evaluated": int(data["total_frames_evaluated"]),
            "flow_files_used": int(data["flow_files_used"]),
            "occlusion_files_used": int(data["occlusion_files_used"]),
            "flow_shape_adjustments": int(data["flow_shape_adjustments"]),
            "full_metrics_json": str(json_path),
            "summary_tsv": str(RESULTS_DIR / f"{COMBO}_ckpt_{step}_summary.tsv"),
            "eval_log": str(RUN_ROOT / "logs" / f"eval_{COMBO}_ckpt_{step}.log"),
            "flow_root": data["flow_root"],
            "tracked_panoptic_dir": data["tracked_output_root"],
        }
        rows.append(row)
        full[str(step)] = data

    all_path = RESULTS_DIR / "tracknet_waft_a2_dav2_zeroshot_all_5checkpoint_results.tsv"
    with all_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "combo\trequested_weight_name\tfeature_encoder\ttraining_route\tcheckpoint_step\t"
            "STQ\tSQ\tAQ\tIoU\ttotal_frames_evaluated\tflow_files_used\t"
            "occlusion_files_used\tflow_shape_adjustments\tfull_metrics_json\t"
            "summary_tsv\teval_log\tflow_root\ttracked_panoptic_dir\n"
        )
        for row in rows:
            handle.write(
                f"{row['combo']}\t{row['requested_weight_name']}\t"
                f"{row['feature_encoder']}\t{row['training_route']}\t"
                f"{row['checkpoint_step']}\t{row['STQ']:.12g}\t"
                f"{row['SQ']:.12g}\t{row['AQ']:.12g}\t{row['IoU']:.12g}\t"
                f"{row['total_frames_evaluated']}\t{row['flow_files_used']}\t"
                f"{row['occlusion_files_used']}\t{row['flow_shape_adjustments']}\t"
                f"{row['full_metrics_json']}\t{row['summary_tsv']}\t"
                f"{row['eval_log']}\t{row['flow_root']}\t{row['tracked_panoptic_dir']}\n"
            )

    full_path = RESULTS_DIR / "tracknet_waft_a2_dav2_zeroshot_all_5checkpoint_full_metrics.json"
    full_path.write_text(json.dumps(full, indent=2, sort_keys=True), encoding="utf-8")

    best = max(rows, key=lambda item: (item["STQ"], item["checkpoint_step"]))
    best_path = RESULTS_DIR / "tracknet_waft_a2_dav2_zeroshot_best_stq_checkpoint_result.tsv"
    with best_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "selection_rule\tcombo\trequested_weight_name\tfeature_encoder\ttraining_route\t"
            "checkpoint_step\tSTQ\tSQ\tAQ\tIoU\ttotal_frames_evaluated\t"
            "flow_files_used\tocclusion_files_used\tflow_shape_adjustments\t"
            "full_metrics_json\tsummary_tsv\teval_log\tflow_root\ttracked_panoptic_dir\n"
        )
        handle.write(
            f"max_STQ_same_row\t{best['combo']}\t{best['requested_weight_name']}\t"
            f"{best['feature_encoder']}\t{best['training_route']}\t"
            f"{best['checkpoint_step']}\t{best['STQ']:.12g}\t"
            f"{best['SQ']:.12g}\t{best['AQ']:.12g}\t{best['IoU']:.12g}\t"
            f"{best['total_frames_evaluated']}\t{best['flow_files_used']}\t"
            f"{best['occlusion_files_used']}\t{best['flow_shape_adjustments']}\t"
            f"{best['full_metrics_json']}\t{best['summary_tsv']}\t"
            f"{best['eval_log']}\t{best['flow_root']}\t{best['tracked_panoptic_dir']}\n"
        )

    explanation_path = RESULTS_DIR / "tracknet_waft_a2_dav2_zeroshot_result_explanation.txt"
    explanation_path.write_text(
        "\n".join([
            "TrackNet + WAFT A2-dav2-zeroshot evaluation",
            "",
            "Input setting:",
            "- Panoptic-DeepLab raw per-frame val predictions are evaluated for five checkpoints.",
            "- TrackNet uses WAFT A2-dav2-zeroshot optical flow and forward-backward occlusion maps for mask propagation.",
            "- WAFT weight: waftv2-ckpts/dav2/zero-shot.pth.",
            "",
            "Metric logic:",
            "- SQ/IoU: KITTI-STEP fixed 19 valid semantic classes, GT void/ignore masked, denominator=19.",
            "- AQ: STQ association term over non-crowd thing tubes; GT void/ignore is masked before AQ accounting.",
            "- STQ: sqrt(AQ * SQ), selected from the same checkpoint row.",
            "",
            "Selection rule:",
            "- 取 STQ 最大值及其对应 SQ/AQ 作为 TrackNet 算法分割和跟踪效果。",
            "",
            f"All five-checkpoint results TSV: {all_path}",
            f"All five-checkpoint full metrics JSON: {full_path}",
            f"Best STQ checkpoint TSV: {best_path}",
        ])
        + "\n",
        encoding="utf-8",
    )

    print(f"all_results_tsv={all_path}")
    print(f"full_metrics_json={full_path}")
    print(f"best_stq_checkpoint_tsv={best_path}")
    print(f"explanation_txt={explanation_path}")
    print(
        "best_stq "
        f"checkpoint_step={best['checkpoint_step']} STQ={best['STQ']:.12g} "
        f"SQ={best['SQ']:.12g} AQ={best['AQ']:.12g}"
    )


if __name__ == "__main__":
    main()
