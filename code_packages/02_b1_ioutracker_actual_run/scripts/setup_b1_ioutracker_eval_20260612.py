#!/usr/bin/env python3
from pathlib import Path
import shutil
import tarfile


ROOT = Path("/home/liurufei/b1_ioutracker_eval_20260612_061000")
SOURCE_FULL_DEEPLAB2 = Path(
    "/home/liurufei/cloud_panopticdeeplab_formal_train_setup_20260611_221040"
    "/payload/deeplab2"
)
B1_ARCHIVE = Path("/home/liurufei/02_b1_ioutracker_key_code.tar.gz")
CKPT_DIR = Path(
    "/home/liurufei/panopticdeeplab_final5_checkpoint_download_20260612_055852"
    "/checkpoints"
)
VAL_TFRECORD_DIR = Path(
    "/home/liurufei/kitti_step_train_val_tfrecord_evidence_20260611_213500"
    "/tfrecords"
)
KITTI_STEP_PANOPTIC_ARCHIVE = Path(
    "/home/liurufei/official_redownload_overlap_evidence_20260611_174500"
    "/segmented_downloads_20260611_180515/kitti-step.tar.gz"
)
PYTHON_BIN = Path("/home/liurufei/miniconda3/envs/deeplab2/bin/python")
STEPS = [26000, 27000, 28000, 29000, 30000]
VAL_PATTERN = str(VAL_TFRECORD_DIR / "val-*.tfrecord")


CONFIG_TEMPLATE = """# proto-file: deeplab2/config.proto
# proto-message: ExperimentOptions
# B1 Panoptic-DeepLab KITTI-STEP val raw prediction export config for checkpoint {step}.
experiment_name: "{experiment_name}"
model_options {{
  initial_checkpoint: ""
  backbone {{
    name: "resnet50"
    output_stride: 32
  }}
  decoder {{
    feature_key: "res5"
    decoder_channels: 256
    aspp_channels: 256
    atrous_rates: 3
    atrous_rates: 6
    atrous_rates: 9
  }}
  panoptic_deeplab {{
    low_level {{
      feature_key: "res3"
      channels_project: 64
    }}
    low_level {{
      feature_key: "res2"
      channels_project: 32
    }}
    instance {{
      low_level_override {{
        feature_key: "res3"
        channels_project: 32
      }}
      low_level_override {{
        feature_key: "res2"
        channels_project: 16
      }}
      instance_decoder_override {{
        feature_key: "res5"
        decoder_channels: 128
        atrous_rates: 3
        atrous_rates: 6
        atrous_rates: 9
      }}
      center_head {{
        output_channels: 1
        head_channels: 32
      }}
      regression_head {{
        output_channels: 2
        head_channels: 32
      }}
    }}
    semantic_head {{
      output_channels: 19
      head_channels: 256
    }}
  }}
}}
trainer_options {{
  num_checkpoints_to_keep: 5
  save_checkpoints_steps: 1000
  save_summaries_steps: 500
  steps_per_loop: 500
  loss_options {{
    semantic_loss {{
      name: "softmax_cross_entropy"
      weight: 1.0
      top_k_percent: 0.2
    }}
    center_loss {{
      name: "mse"
      weight: 200
    }}
    regression_loss {{
      name: "l1"
      weight: 0.01
    }}
  }}
  solver_options {{
    use_sync_batchnorm: false
    base_learning_rate: 0.00001
    training_number_of_steps: 30000
  }}
}}
train_dataset_options {{
  dataset: "kitti_step"
  file_pattern: "__NOT_USED_IN_EVAL_MODE__"
  batch_size: 32
  crop_size: 385
  crop_size: 1249
  min_resize_value: 0
  max_resize_value: 0
  augmentations {{
    min_scale_factor: 0.5
    max_scale_factor: 2.0
    scale_factor_step_size: 0.1
  }}
  increase_small_instance_weights: true
  small_instance_weight: 3.0
}}
eval_dataset_options {{
  dataset: "kitti_step"
  file_pattern: "{val_pattern}"
  batch_size: 1
  crop_size: 385
  crop_size: 1249
  min_resize_value: 0
  max_resize_value: 0
  increase_small_instance_weights: true
  small_instance_weight: 3.0
}}
evaluator_options {{
  eval_steps: -1
  continuous_eval_timeout: 10000
  stuff_area_limit: 0
  center_score_threshold: 0.1
  nms_kernel: 13
  save_predictions: false
  override_save_dir: "{raw_output_dir}"
  save_raw_predictions: true
  raw_panoptic_format: "three_channel_png"
  convert_raw_to_eval_ids: false
  merge_semantic_and_instance_with_tf_op: false
}}
"""


def must_exist(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def copy_overlay(src: Path, dst: Path) -> None:
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def safe_extract_val_panoptic(archive: Path, output_root: Path) -> int:
    count = 0
    prefix = "kitti-step/panoptic_maps/val/"
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe tar member: {member.name}")
            target = output_root / member_path
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            count += 1
    return count


def main() -> None:
    for path in [
        ROOT,
        SOURCE_FULL_DEEPLAB2,
        B1_ARCHIVE,
        CKPT_DIR,
        VAL_TFRECORD_DIR,
        KITTI_STEP_PANOPTIC_ARCHIVE,
        PYTHON_BIN,
    ]:
        must_exist(path)

    for subdir in [
        "code",
        "configs",
        "eval_model_roots",
        "gt_from_official_archive",
        "logs",
        "notes",
        "raw_predictions",
        "records",
        "results",
        "source_02_b1_ioutracker_key_code",
        "tracked_predictions",
    ]:
        (ROOT / subdir).mkdir(exist_ok=True)

    val_files = sorted(VAL_TFRECORD_DIR.glob("val-*.tfrecord"))
    if len(val_files) != 10:
        raise RuntimeError(f"Expected 10 val TFRecords, found {len(val_files)}")

    code_dst = ROOT / "code" / "deeplab2"
    if code_dst.exists():
        raise FileExistsError(code_dst)
    shutil.copytree(SOURCE_FULL_DEEPLAB2, code_dst, symlinks=True)

    source_02 = ROOT / "source_02_b1_ioutracker_key_code"
    with tarfile.open(B1_ARCHIVE, "r:gz") as tf:
        tf.extractall(source_02)
    source_02_root = source_02
    if not (source_02_root / "deeplab2").is_dir():
        # The archive entries start with "./"; tarfile normalizes them under
        # source_02, but this guard keeps the recorded path explicit.
        raise FileNotFoundError(source_02_root / "deeplab2")

    official_tracker_copy = code_dst / "tracker" / "iou_tracker_official_before_b1_overlay.py"
    shutil.copy2(code_dst / "tracker" / "iou_tracker.py", official_tracker_copy)
    copy_overlay(source_02_root / "deeplab2", code_dst)
    shutil.copy2(
        source_02_root / "scripts" / "evaluate_ioutracker_19class.py",
        ROOT / "scripts" / "evaluate_ioutracker_19class_from_02.py",
    )

    gt_extract_root = ROOT / "gt_from_official_archive"
    gt_count = safe_extract_val_panoptic(KITTI_STEP_PANOPTIC_ARCHIVE, gt_extract_root)
    gt_panoptic_val = gt_extract_root / "kitti-step" / "panoptic_maps" / "val"
    if gt_count != 2981:
        raise RuntimeError(f"Expected 2981 val panoptic maps, extracted {gt_count}")

    for step in STEPS:
        ckpt_prefix = CKPT_DIR / f"ckpt-{step}"
        must_exist(Path(str(ckpt_prefix) + ".index"))
        must_exist(Path(str(ckpt_prefix) + ".data-00000-of-00001"))
        experiment_name = f"b1_panopticdeeplab_ioutracker_export_ckpt_{step}"
        model_root = ROOT / "eval_model_roots" / f"ckpt_{step}"
        model_dir = model_root / experiment_name
        model_dir.mkdir(parents=True, exist_ok=True)
        for suffix in [".index", ".data-00000-of-00001"]:
            target = model_dir / f"ckpt-{step}{suffix}"
            if target.exists():
                raise FileExistsError(target)
            target.symlink_to(Path(str(ckpt_prefix) + suffix))
        (model_dir / "checkpoint").write_text(
            f'model_checkpoint_path: "ckpt-{step}"\n'
            f'all_model_checkpoint_paths: "ckpt-{step}"\n',
            encoding="utf-8",
        )
        config_path = ROOT / "configs" / f"b1_ioutracker_export_ckpt_{step}.textproto"
        config_path.write_text(
            CONFIG_TEMPLATE.format(
                step=step,
                experiment_name=experiment_name,
                val_pattern=VAL_PATTERN,
                raw_output_dir=ROOT / "raw_predictions" / f"ckpt_{step}",
            ),
            encoding="utf-8",
        )

    with (ROOT / "records" / "inputs_resolved.tsv").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        handle.write("key\tpath_or_value\n")
        rows = [
            ("eval_root", ROOT),
            ("source_full_deeplab2_copy_from", SOURCE_FULL_DEEPLAB2),
            ("actual_code_root", code_dst),
            ("b1_archive", B1_ARCHIVE),
            ("b1_archive_extracted_to", source_02_root),
            ("b1_overlay_source", source_02_root / "deeplab2"),
            ("official_tracker_before_overlay_copy", official_tracker_copy),
            ("actual_ioutracker", code_dst / "tracker" / "iou_tracker.py"),
            ("actual_metric_code", code_dst / "evaluation" / "segmentation_and_tracking_quality_kitti_step_19class_audit.py"),
            ("actual_eval_script", ROOT / "scripts" / "evaluate_ioutracker_19class_from_02.py"),
            ("checkpoint_dir", CKPT_DIR),
            ("val_tfrecord_pattern", VAL_PATTERN),
            ("val_tfrecord_count", len(val_files)),
            ("kitti_step_panoptic_archive", KITTI_STEP_PANOPTIC_ARCHIVE),
            ("gt_panoptic_val_root", gt_panoptic_val),
            ("gt_panoptic_val_png_count", gt_count),
            ("python_bin", PYTHON_BIN),
        ]
        for key, value in rows:
            handle.write(f"{key}\t{value}\n")
        for step in STEPS:
            handle.write(f"checkpoint_prefix\t{CKPT_DIR / f'ckpt-{step}'}\n")

    with (ROOT / "results" / "b1_ioutracker_eval_manifest.tsv").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        handle.write(
            "checkpoint_step\tcheckpoint_prefix\tconfig_path\tmodel_root\t"
            "raw_output_dir\texport_log_path\ttracker_json_path\ttracker_tsv_path\n"
        )
        for step in STEPS:
            handle.write(
                f"{step}\t{CKPT_DIR / f'ckpt-{step}'}\t"
                f"{ROOT / 'configs' / f'b1_ioutracker_export_ckpt_{step}.textproto'}\t"
                f"{ROOT / 'eval_model_roots' / f'ckpt_{step}'}\t"
                f"{ROOT / 'raw_predictions' / f'ckpt_{step}'}\t"
                f"{ROOT / 'logs' / f'export_raw_ckpt_{step}.log'}\t"
                f"{ROOT / 'results' / f'b1_ioutracker_ckpt_{step}_full_metrics.json'}\t"
                f"{ROOT / 'results' / f'b1_ioutracker_ckpt_{step}_summary.tsv'}\n"
            )

    metric_note = f"""B1 Panoptic-DeepLab IoUTracker metric code check

This run uses a new copied code tree:
{code_dst}

Copied full DeepLab2 source before B1 overlay:
{SOURCE_FULL_DEEPLAB2}

User-provided B1 code archive:
{B1_ARCHIVE}

Actual B1 overlay source:
{source_02_root / 'deeplab2'}

Actual evaluation script:
{ROOT / 'scripts' / 'evaluate_ioutracker_19class_from_02.py'}

Actual IoUTracker code:
{code_dst / 'tracker' / 'iou_tracker.py'}

Actual STQ/SQ/AQ metric code:
{code_dst / 'evaluation' / 'segmentation_and_tracking_quality_kitti_step_19class_audit.py'}

19-class and void/ignore inspection conclusion:
- KITTI-STEP dataset descriptor used by the script requires num_classes=19 and ignore_label=255.
- SQ/IoU code maps GT ignore label 255 to the extra confusion-matrix row, removes GT ignore/void rows before IoU, and averages over fixed valid class ids 0..18. SQ denominator is 19, not 20.
- AQ in this code is not a 19-class mIoU. It is the STQ association term over non-crowd thing tubes after IoUTracker track-id assignment.
- AQ thing classes come from KITTI-STEP class_has_instances_list=(11, 13).
- In the actual metric copy used here, GT void/ignore pixels are masked before AQ tube-area, prediction-area, intersection, and union-like denominator accounting: label_mask and prediction_mask are both ANDed with valid_gt_pixels.
- Therefore void/ignore is not treated as a 20th semantic class for SQ, and GT void/ignore pixels do not create valid AQ tube statistics in this audited B1 run.
- Final model selection rule is max STQ. The reported SQ and AQ for the selected checkpoint must come from the same max-STQ row, not from separate SQ/AQ maxima.

No official_metric_raw_or_reference_result file is generated by this run.
"""
    (ROOT / "results" / "b1_ioutracker_19class_void_logic_check.txt").write_text(
        metric_note, encoding="utf-8"
    )
    print(f"eval_root={ROOT}")
    print(f"inputs_record={ROOT / 'records' / 'inputs_resolved.tsv'}")
    print(f"manifest={ROOT / 'results' / 'b1_ioutracker_eval_manifest.tsv'}")
    print(f"metric_note={ROOT / 'results' / 'b1_ioutracker_19class_void_logic_check.txt'}")


if __name__ == "__main__":
    main()
