#!/usr/bin/env python3
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
COMBOS = ["raft_chairs_large", "raft_things_large", "raft_small_small"]
STEPS = [26000, 27000, 28000, 29000, 30000]


def main() -> None:
    rows = []
    full = {}
    for combo in COMBOS:
        full[combo] = {}
        for step in STEPS:
            json_path = RESULTS_DIR / f"{combo}_ckpt_{step}_full_metrics.json"
            if not json_path.is_file():
                raise FileNotFoundError(json_path)
            data = json.loads(json_path.read_text(encoding="utf-8"))
            row = {
                "combo": combo,
                "model_kind": data["model_kind"],
                "weight_name": data["weight_name"],
                "checkpoint_step": step,
                "STQ": float(data["STQ"]),
                "SQ": float(data["SQ"]),
                "AQ": float(data["AQ"]),
                "IoU": float(data["IoU"]),
                "total_frames_evaluated": int(data["total_frames_evaluated"]),
                "flow_files_used": int(data["flow_files_used"]),
                "occlusion_files_used": int(data["occlusion_files_used"]),
                "full_metrics_json": str(json_path),
                "summary_tsv": str(RESULTS_DIR / f"{combo}_ckpt_{step}_summary.tsv"),
                "eval_log": str(ROOT / "logs" / f"eval_{combo}_ckpt_{step}.log"),
                "flow_root": str(ROOT / "flow" / combo),
                "tracked_panoptic_dir": str(ROOT / "tracked_predictions" / combo / f"ckpt_{step}"),
            }
            rows.append(row)
            full[combo][str(step)] = data

    all_path = RESULTS_DIR / "b3_raft_all_combos_5checkpoint_stq_sq_aq_results.tsv"
    with all_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "combo\tmodel_kind\tweight_name\tcheckpoint_step\tSTQ\tSQ\tAQ\tIoU\t"
            "total_frames_evaluated\tflow_files_used\tocclusion_files_used\t"
            "full_metrics_json\tsummary_tsv\teval_log\tflow_root\ttracked_panoptic_dir\n"
        )
        for row in rows:
            handle.write(
                f"{row['combo']}\t{row['model_kind']}\t{row['weight_name']}\t"
                f"{row['checkpoint_step']}\t{row['STQ']:.12g}\t"
                f"{row['SQ']:.12g}\t{row['AQ']:.12g}\t{row['IoU']:.12g}\t"
                f"{row['total_frames_evaluated']}\t{row['flow_files_used']}\t"
                f"{row['occlusion_files_used']}\t{row['full_metrics_json']}\t"
                f"{row['summary_tsv']}\t{row['eval_log']}\t{row['flow_root']}\t"
                f"{row['tracked_panoptic_dir']}\n"
            )

    full_path = RESULTS_DIR / "b3_raft_all_combos_5checkpoint_full_metrics.json"
    full_path.write_text(json.dumps(full, indent=2, sort_keys=True), encoding="utf-8")

    best_rows = []
    for combo in COMBOS:
        combo_rows = [row for row in rows if row["combo"] == combo]
        best_rows.append(max(combo_rows, key=lambda item: (item["STQ"], item["checkpoint_step"])))

    best_by_combo_path = RESULTS_DIR / "b3_raft_best_stq_per_combo.tsv"
    with best_by_combo_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "selection_rule\tcombo\tmodel_kind\tweight_name\tcheckpoint_step\t"
            "STQ\tSQ\tAQ\tIoU\ttotal_frames_evaluated\tflow_files_used\t"
            "occlusion_files_used\tfull_metrics_json\tsummary_tsv\teval_log\t"
            "flow_root\ttracked_panoptic_dir\n"
        )
        for row in best_rows:
            handle.write(
                f"max_STQ_same_combo_same_row\t{row['combo']}\t{row['model_kind']}\t"
                f"{row['weight_name']}\t{row['checkpoint_step']}\t"
                f"{row['STQ']:.12g}\t{row['SQ']:.12g}\t{row['AQ']:.12g}\t"
                f"{row['IoU']:.12g}\t{row['total_frames_evaluated']}\t"
                f"{row['flow_files_used']}\t{row['occlusion_files_used']}\t"
                f"{row['full_metrics_json']}\t{row['summary_tsv']}\t"
                f"{row['eval_log']}\t{row['flow_root']}\t{row['tracked_panoptic_dir']}\n"
            )

    best_aq = max(rows, key=lambda item: (item["AQ"], item["STQ"], item["checkpoint_step"]))
    best_aq_path = RESULTS_DIR / "b3_raft_best_aq_legal_combo_result.tsv"
    with best_aq_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "selection_rule\tcombo\tmodel_kind\tweight_name\tcheckpoint_step\t"
            "STQ\tSQ\tAQ\tIoU\ttotal_frames_evaluated\tflow_files_used\t"
            "occlusion_files_used\tfull_metrics_json\tsummary_tsv\teval_log\t"
            "flow_root\ttracked_panoptic_dir\n"
        )
        row = best_aq
        handle.write(
            f"max_AQ_legal_combo_same_row\t{row['combo']}\t{row['model_kind']}\t"
            f"{row['weight_name']}\t{row['checkpoint_step']}\t"
            f"{row['STQ']:.12g}\t{row['SQ']:.12g}\t{row['AQ']:.12g}\t"
            f"{row['IoU']:.12g}\t{row['total_frames_evaluated']}\t"
            f"{row['flow_files_used']}\t{row['occlusion_files_used']}\t"
            f"{row['full_metrics_json']}\t{row['summary_tsv']}\t"
            f"{row['eval_log']}\t{row['flow_root']}\t{row['tracked_panoptic_dir']}\n"
        )

    best_stq = max(rows, key=lambda item: (item["STQ"], item["AQ"], item["checkpoint_step"]))
    best_stq_path = RESULTS_DIR / "b3_raft_best_stq_overall_legal_combo_result.tsv"
    with best_stq_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "selection_rule\tcombo\tmodel_kind\tweight_name\tcheckpoint_step\t"
            "STQ\tSQ\tAQ\tIoU\ttotal_frames_evaluated\tflow_files_used\t"
            "occlusion_files_used\tfull_metrics_json\tsummary_tsv\teval_log\t"
            "flow_root\ttracked_panoptic_dir\n"
        )
        row = best_stq
        handle.write(
            f"max_STQ_legal_combo_same_row\t{row['combo']}\t{row['model_kind']}\t"
            f"{row['weight_name']}\t{row['checkpoint_step']}\t"
            f"{row['STQ']:.12g}\t{row['SQ']:.12g}\t{row['AQ']:.12g}\t"
            f"{row['IoU']:.12g}\t{row['total_frames_evaluated']}\t"
            f"{row['flow_files_used']}\t{row['occlusion_files_used']}\t"
            f"{row['full_metrics_json']}\t{row['summary_tsv']}\t"
            f"{row['eval_log']}\t{row['flow_root']}\t{row['tracked_panoptic_dir']}\n"
        )

    explanation_path = RESULTS_DIR / "b3_raft_final_result_explanation.txt"
    metric_note = (RESULTS_DIR / "b3_raft_19class_void_logic_check.txt").read_text(
        encoding="utf-8"
    )
    lines = [
        "B3 RAFT five-checkpoint evaluation result",
        "",
        f"Evaluation root: {ROOT}",
        "",
        "All combinations and checkpoints:",
        "combo\tcheckpoint_step\tSTQ\tSQ\tAQ\tIoU\ttotal_frames_evaluated",
    ]
    for row in rows:
        lines.append(
            f"{row['combo']}\t{row['checkpoint_step']}\t{row['STQ']:.12g}\t"
            f"{row['SQ']:.12g}\t{row['AQ']:.12g}\t{row['IoU']:.12g}\t"
            f"{row['total_frames_evaluated']}"
        )
    lines.extend(
        [
            "",
            "Selection rule:",
            "For each combo, select max STQ. STQ/SQ/AQ are from the same row.",
            "Best AQ legal-combo result also reports STQ/SQ/AQ from the same row.",
            "",
            f"all_results_tsv\t{all_path}",
            f"full_metrics_json\t{full_path}",
            f"best_stq_per_combo_tsv\t{best_by_combo_path}",
            f"best_aq_legal_combo_tsv\t{best_aq_path}",
            f"best_stq_overall_legal_combo_tsv\t{best_stq_path}",
            "",
            metric_note,
        ]
    )
    explanation_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"all_results_tsv={all_path}")
    print(f"full_metrics_json={full_path}")
    print(f"best_stq_per_combo_tsv={best_by_combo_path}")
    print(f"best_aq_legal_combo_tsv={best_aq_path}")
    print(f"best_stq_overall_legal_combo_tsv={best_stq_path}")
    print(f"explanation_txt={explanation_path}")
    for row in best_rows:
        print(
            "best_stq_per_combo "
            f"combo={row['combo']} checkpoint_step={row['checkpoint_step']} "
            f"STQ={row['STQ']:.12g} SQ={row['SQ']:.12g} AQ={row['AQ']:.12g}"
        )
    print(
        "best_aq_legal_combo "
        f"combo={best_aq['combo']} checkpoint_step={best_aq['checkpoint_step']} "
        f"STQ={best_aq['STQ']:.12g} SQ={best_aq['SQ']:.12g} AQ={best_aq['AQ']:.12g}"
    )


if __name__ == "__main__":
    main()
