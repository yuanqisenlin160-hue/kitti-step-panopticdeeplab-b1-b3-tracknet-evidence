#!/usr/bin/env python3
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STEPS = [26000, 27000, 28000, 29000, 30000]


def main() -> None:
    rows = []
    full = {}
    for step in STEPS:
        json_path = ROOT / "results" / f"b1_ioutracker_ckpt_{step}_full_metrics.json"
        if not json_path.is_file():
            raise FileNotFoundError(json_path)
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for key in ["STQ", "SQ", "AQ", "IoU", "total_frames_evaluated"]:
            if key not in data:
                raise KeyError(f"{key} missing in {json_path}")
        row = {
            "checkpoint_step": step,
            "STQ": float(data["STQ"]),
            "SQ": float(data["SQ"]),
            "AQ": float(data["AQ"]),
            "IoU": float(data["IoU"]),
            "total_frames_evaluated": int(data["total_frames_evaluated"]),
            "full_metrics_json": str(json_path),
            "summary_tsv": str(ROOT / "results" / f"b1_ioutracker_ckpt_{step}_summary.tsv"),
            "export_log": str(ROOT / "logs" / f"export_raw_ckpt_{step}.log"),
            "tracker_log": str(ROOT / "logs" / f"ioutracker_ckpt_{step}.log"),
            "raw_panoptic_dir": str(ROOT / "raw_predictions" / f"ckpt_{step}" / "raw_panoptic"),
            "tracked_panoptic_dir": str(ROOT / "tracked_predictions" / f"ckpt_{step}"),
        }
        rows.append(row)
        full[str(step)] = data

    best = max(rows, key=lambda item: (item["STQ"], item["checkpoint_step"]))

    summary_path = ROOT / "results" / "b1_ioutracker_5checkpoint_stq_sq_aq_results.tsv"
    with summary_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "checkpoint_step\tSTQ\tSQ\tAQ\tIoU\ttotal_frames_evaluated\t"
            "full_metrics_json\tsummary_tsv\texport_log\ttracker_log\t"
            "raw_panoptic_dir\ttracked_panoptic_dir\n"
        )
        for row in rows:
            handle.write(
                f"{row['checkpoint_step']}\t{row['STQ']:.12g}\t"
                f"{row['SQ']:.12g}\t{row['AQ']:.12g}\t{row['IoU']:.12g}\t"
                f"{row['total_frames_evaluated']}\t{row['full_metrics_json']}\t"
                f"{row['summary_tsv']}\t{row['export_log']}\t{row['tracker_log']}\t"
                f"{row['raw_panoptic_dir']}\t{row['tracked_panoptic_dir']}\n"
            )

    full_path = ROOT / "results" / "b1_ioutracker_5checkpoint_full_eval_metrics.json"
    full_path.write_text(json.dumps(full, indent=2, sort_keys=True), encoding="utf-8")

    best_path = ROOT / "results" / "b1_ioutracker_best_stq_checkpoint_result.tsv"
    with best_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "selection_rule\tcheckpoint_step\tSTQ\tSQ\tAQ\tIoU\t"
            "total_frames_evaluated\tfull_metrics_json\tsummary_tsv\t"
            "export_log\ttracker_log\traw_panoptic_dir\ttracked_panoptic_dir\n"
        )
        handle.write(
            f"max_STQ_same_row\t{best['checkpoint_step']}\t"
            f"{best['STQ']:.12g}\t{best['SQ']:.12g}\t{best['AQ']:.12g}\t"
            f"{best['IoU']:.12g}\t{best['total_frames_evaluated']}\t"
            f"{best['full_metrics_json']}\t{best['summary_tsv']}\t"
            f"{best['export_log']}\t{best['tracker_log']}\t"
            f"{best['raw_panoptic_dir']}\t{best['tracked_panoptic_dir']}\n"
        )

    result_note = ROOT / "results" / "b1_ioutracker_final_result_explanation.txt"
    metric_note = (ROOT / "results" / "b1_ioutracker_19class_void_logic_check.txt").read_text(
        encoding="utf-8"
    )
    lines = [
        "B1 Panoptic-DeepLab IoUTracker five-checkpoint evaluation result",
        "",
        f"Evaluation root: {ROOT}",
        "",
        "Five-checkpoint result table:",
        "checkpoint_step\tSTQ\tSQ\tAQ\tIoU\ttotal_frames_evaluated",
    ]
    for row in rows:
        lines.append(
            f"{row['checkpoint_step']}\t{row['STQ']:.12g}\t"
            f"{row['SQ']:.12g}\t{row['AQ']:.12g}\t"
            f"{row['IoU']:.12g}\t{row['total_frames_evaluated']}"
        )
    lines.extend(
        [
            "",
            "Selection rule:",
            "Select the checkpoint with maximum STQ. SQ and AQ are taken from the same row as that checkpoint.",
            "",
            "Selected max-STQ same-row result:",
            "checkpoint_step\tSTQ\tSQ\tAQ\tIoU\ttotal_frames_evaluated",
            f"{best['checkpoint_step']}\t{best['STQ']:.12g}\t"
            f"{best['SQ']:.12g}\t{best['AQ']:.12g}\t"
            f"{best['IoU']:.12g}\t{best['total_frames_evaluated']}",
            "",
            "Main files:",
            f"five_checkpoint_summary_tsv\t{summary_path}",
            f"five_checkpoint_full_json\t{full_path}",
            f"best_stq_same_row_tsv\t{best_path}",
            "",
            metric_note,
        ]
    )
    result_note.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"summary_tsv={summary_path}")
    print(f"full_metrics_json={full_path}")
    print(f"best_result_tsv={best_path}")
    print(f"result_note={result_note}")
    print(
        "best_same_row="
        f"checkpoint_step={best['checkpoint_step']} "
        f"STQ={best['STQ']:.12g} SQ={best['SQ']:.12g} AQ={best['AQ']:.12g}"
    )


if __name__ == "__main__":
    main()
