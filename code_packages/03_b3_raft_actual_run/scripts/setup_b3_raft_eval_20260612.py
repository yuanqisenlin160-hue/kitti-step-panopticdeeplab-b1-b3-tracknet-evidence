#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import hashlib
import shutil
import tarfile
import zipfile


ROOT = Path("/home/liurufei/b3_raft_kitti_step_eval_20260612_074000")
B3_ARCHIVE = Path("/home/liurufei/03_b3_raft_things_large_key_code.tar.gz")
B1_ROOT = Path("/home/liurufei/b1_ioutracker_eval_20260612_061000")
B1_CODE = B1_ROOT / "code" / "deeplab2"
B1_RAW_ROOT = B1_ROOT / "raw_predictions"
CKPT_DIR = Path(
    "/home/liurufei/panopticdeeplab_final5_checkpoint_download_20260612_055852"
    "/checkpoints"
)
VAL_TFRECORD_DIR = Path(
    "/home/liurufei/kitti_step_train_val_tfrecord_evidence_20260611_213500"
    "/tfrecords"
)
IMAGE_PANOPTIC_HASH_TSV = Path(
    "/home/liurufei/kitti_step_train_val_tfrecord_evidence_20260611_213500"
    "/kitti_step_train_val_images_panoptic_sha256.tsv"
)
KITTI_TRACKING_IMAGE_ZIP = Path(
    "/home/liurufei/official_redownload_overlap_evidence_20260611_174500"
    "/segmented_downloads_20260611_180515/data_tracking_image_2.zip"
)
KITTI_STEP_PANOPTIC_TAR = Path(
    "/home/liurufei/official_redownload_overlap_evidence_20260611_174500"
    "/segmented_downloads_20260611_180515/kitti-step.tar.gz"
)
RAFT_WEIGHT_DIR = Path(
    "/home/liurufei/raft_official_weights_evidence_20260611_173707"
    "/extracted_weights/models"
)
RAFT_WEIGHT_SHA_TSV = Path(
    "/home/liurufei/raft_official_weights_evidence_20260611_173707"
    "/raft_official_weights_sha256.tsv"
)
STEPS = [26000, 27000, 28000, 29000, 30000]
COMBOS = {
    "raft_chairs_large": ("large", "raft-chairs.pth", False),
    "raft_things_large": ("large", "raft-things.pth", False),
    "raft_small_small": ("small", "raft-small.pth", True),
}
FORBIDDEN = {"raft-sintel.pth", "raft-kitti.pth"}


def must_exist(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_expected_hashes() -> dict[str, str]:
    expected = {}
    with IMAGE_PANOPTIC_HASH_TSV.open("r", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        idx = {name: i for i, name in enumerate(header)}
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != len(header):
                continue
            logical = fields[idx["logical_path"]]
            expected[logical] = fields[idx["sha256"]]
    return expected


def safe_extract_tar_subset(archive: Path, members_prefix: str, out_root: Path) -> int:
    count = 0
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.startswith(members_prefix):
                continue
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe tar member: {member.name}")
            rel_parts = member_path.parts
            # kitti-step/panoptic_maps/val/0002/000009.png -> KITTI-STEP/...
            if len(rel_parts) < 5:
                continue
            target = (
                out_root
                / "KITTI-STEP"
                / "panoptic_maps"
                / "val"
                / rel_parts[-2]
                / rel_parts[-1]
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            count += 1
    return count


def safe_extract_user_archive(archive: Path, out_root: Path) -> None:
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe tar member: {member.name}")
        tf.extractall(out_root)


def extract_val_images(out_root: Path, expected_hashes: dict[str, str]) -> int:
    val_rows = [
        logical for logical in sorted(expected_hashes)
        if logical.startswith("KITTI-STEP/images/val/")
    ]
    if len(val_rows) != 2981:
        raise RuntimeError(f"Expected 2981 val RGB images in TSV, got {len(val_rows)}")

    check_path = ROOT / "records" / "val_images_extract_sha256_check.tsv"
    count = 0
    with zipfile.ZipFile(KITTI_TRACKING_IMAGE_ZIP) as zf, check_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as check:
        check.write("logical_path\tzip_member\tlocal_path\tsize_bytes\texpected_sha256\tactual_sha256\tstatus\n")
        names = set(zf.namelist())
        for logical in val_rows:
            parts = logical.split("/")
            sequence = parts[-2]
            frame = parts[-1]
            member = f"training/image_02/{sequence}/{frame}"
            if member not in names:
                raise FileNotFoundError(member)
            target = out_root / logical
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            actual = sha256_file(target)
            expected = expected_hashes[logical]
            status = "OK" if actual == expected else "MISMATCH"
            if status != "OK":
                raise RuntimeError(f"SHA256 mismatch for {logical}")
            check.write(
                f"{logical}\t{member}\t{target}\t{target.stat().st_size}\t"
                f"{expected}\t{actual}\t{status}\n"
            )
            count += 1
    return count


def verify_val_panoptic(out_root: Path, expected_hashes: dict[str, str]) -> int:
    val_rows = [
        logical for logical in sorted(expected_hashes)
        if logical.startswith("KITTI-STEP/panoptic_maps/val/")
    ]
    if len(val_rows) != 2981:
        raise RuntimeError(f"Expected 2981 val panoptic maps in TSV, got {len(val_rows)}")
    check_path = ROOT / "records" / "val_panoptic_extract_sha256_check.tsv"
    with check_path.open("w", encoding="utf-8", newline="\n") as check:
        check.write("logical_path\tlocal_path\tsize_bytes\texpected_sha256\tactual_sha256\tstatus\n")
        for logical in val_rows:
            target = out_root / logical
            if not target.is_file():
                raise FileNotFoundError(target)
            actual = sha256_file(target)
            expected = expected_hashes[logical]
            status = "OK" if actual == expected else "MISMATCH"
            if status != "OK":
                raise RuntimeError(f"SHA256 mismatch for {logical}")
            check.write(
                f"{logical}\t{target}\t{target.stat().st_size}\t"
                f"{expected}\t{actual}\t{status}\n"
            )
    return len(val_rows)


def parse_raft_weight_expected() -> dict[str, str]:
    expected = {}
    with RAFT_WEIGHT_SHA_TSV.open("r", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        idx = {name: i for i, name in enumerate(header)}
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != len(header):
                continue
            expected[Path(fields[idx["logical_path"]]).name] = fields[idx["sha256"]]
    return expected


def main() -> None:
    for path in [
        ROOT,
        B3_ARCHIVE,
        B1_ROOT,
        B1_CODE,
        B1_RAW_ROOT,
        CKPT_DIR,
        VAL_TFRECORD_DIR,
        IMAGE_PANOPTIC_HASH_TSV,
        KITTI_TRACKING_IMAGE_ZIP,
        KITTI_STEP_PANOPTIC_TAR,
        RAFT_WEIGHT_DIR,
        RAFT_WEIGHT_SHA_TSV,
    ]:
        must_exist(path)

    for sub in [
        "code",
        "data",
        "flow",
        "logs",
        "logs_flow",
        "raw_predictions",
        "records",
        "results",
        "source_03_b3_raft_things_large_key_code",
        "tracked_predictions",
    ]:
        (ROOT / sub).mkdir(exist_ok=True)

    source_03 = ROOT / "source_03_b3_raft_things_large_key_code"
    safe_extract_user_archive(B3_ARCHIVE, source_03)

    code_deeplab2 = ROOT / "code" / "deeplab2"
    if code_deeplab2.exists():
        raise FileExistsError(code_deeplab2)
    shutil.copytree(B1_CODE, code_deeplab2, symlinks=True)

    code_raft = ROOT / "code" / "RAFT"
    if code_raft.exists():
        raise FileExistsError(code_raft)
    shutil.copytree(source_03 / "RAFT", code_raft)

    data_root = ROOT / "data"
    expected_hashes = read_expected_hashes()
    image_count = extract_val_images(data_root, expected_hashes)
    panoptic_count = safe_extract_tar_subset(
        KITTI_STEP_PANOPTIC_TAR, "kitti-step/panoptic_maps/val/", data_root
    )
    if panoptic_count != 2981:
        raise RuntimeError(f"Expected 2981 val panoptic maps, extracted {panoptic_count}")
    verify_val_panoptic(data_root, expected_hashes)

    val_tfrecords = sorted(VAL_TFRECORD_DIR.glob("val-*.tfrecord"))
    if len(val_tfrecords) != 10:
        raise RuntimeError(f"Expected 10 val TFRecords, found {len(val_tfrecords)}")

    for step in STEPS:
        prefix = CKPT_DIR / f"ckpt-{step}"
        must_exist(Path(str(prefix) + ".index"))
        must_exist(Path(str(prefix) + ".data-00000-of-00001"))
        source_raw = B1_RAW_ROOT / f"ckpt_{step}" / "raw_panoptic"
        if len(list(source_raw.rglob("*.png"))) != 2981:
            raise RuntimeError(f"Expected 2981 B1 raw PNGs for ckpt-{step}: {source_raw}")
        target_parent = ROOT / "raw_predictions" / f"ckpt_{step}"
        target_parent.mkdir(parents=True, exist_ok=True)
        target_link = target_parent / "raw_panoptic"
        if target_link.exists() or target_link.is_symlink():
            raise FileExistsError(target_link)
        target_link.symlink_to(source_raw)

    expected_raft = parse_raft_weight_expected()
    with (ROOT / "records" / "raft_allowed_weights_sha256.tsv").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        handle.write("combo\tmodel_kind\tsmall_flag\tweight_path\tsize_bytes\texpected_sha256\tactual_sha256\tstatus\n")
        for combo, (model_kind, weight_name, small_flag) in COMBOS.items():
            if weight_name in FORBIDDEN:
                raise RuntimeError(f"Forbidden weight in allowed combo: {weight_name}")
            if model_kind == "small" and weight_name != "raft-small.pth":
                raise RuntimeError(f"Illegal small combo: {combo} -> {weight_name}")
            if model_kind == "large" and weight_name not in {"raft-chairs.pth", "raft-things.pth"}:
                raise RuntimeError(f"Illegal large combo: {combo} -> {weight_name}")
            path = RAFT_WEIGHT_DIR / weight_name
            must_exist(path)
            actual = sha256_file(path)
            expected = expected_raft[weight_name]
            status = "OK" if actual == expected else "MISMATCH"
            if status != "OK":
                raise RuntimeError(f"RAFT weight SHA256 mismatch for {path}")
            handle.write(
                f"{combo}\t{model_kind}\t{str(small_flag).lower()}\t{path}\t"
                f"{path.stat().st_size}\t{expected}\t{actual}\t{status}\n"
            )

    with (ROOT / "records" / "inputs_resolved.tsv").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        handle.write("key\tpath_or_value\n")
        rows = [
            ("b3_root", ROOT),
            ("b3_archive", B3_ARCHIVE),
            ("source_03_extracted_to", source_03),
            ("actual_deeplab2_code_root", code_deeplab2),
            ("actual_raft_code_root", code_raft),
            ("checkpoint_dir", CKPT_DIR),
            ("val_tfrecord_pattern", str(VAL_TFRECORD_DIR / "val-*.tfrecord")),
            ("val_tfrecord_count", len(val_tfrecords)),
            ("val_image_root", data_root / "KITTI-STEP" / "images" / "val"),
            ("val_image_count", image_count),
            ("val_panoptic_gt_root", data_root / "KITTI-STEP" / "panoptic_maps" / "val"),
            ("val_panoptic_gt_count", panoptic_count),
            ("kitti_tracking_image_zip", KITTI_TRACKING_IMAGE_ZIP),
            ("kitti_step_panoptic_tar", KITTI_STEP_PANOPTIC_TAR),
            ("b1_raw_prediction_source_root", B1_RAW_ROOT),
            ("raft_weight_dir", RAFT_WEIGHT_DIR),
            ("forbidden_raft_sintel_present_not_used", RAFT_WEIGHT_DIR / "raft-sintel.pth"),
            ("forbidden_raft_kitti_present_not_used", RAFT_WEIGHT_DIR / "raft-kitti.pth"),
        ]
        for key, value in rows:
            handle.write(f"{key}\t{value}\n")
        for step in STEPS:
            handle.write(f"checkpoint_prefix\t{CKPT_DIR / f'ckpt-{step}'}\n")
            handle.write(
                f"raw_panoptic_ckpt_{step}\t"
                f"{ROOT / 'raw_predictions' / f'ckpt_{step}' / 'raw_panoptic'}\n"
            )

    metric_note = ROOT / "results" / "b3_raft_19class_void_logic_check.txt"
    metric_note.write_text(
        "\n".join([
            "B3 RAFT 19-class / void metric check",
            "",
            f"Actual metric code: {code_deeplab2 / 'evaluation' / 'segmentation_and_tracking_quality_kitti_step_19class_audit.py'}",
            f"Actual tracker code: {code_deeplab2 / 'tracker' / 'iou_tracker.py'}",
            "",
            "SQ/IoU:",
            "- KITTI-STEP dataset descriptor must have num_classes=19 and ignore_label=255.",
            "- The audit STQuality code maps GT void/ignore label 255 to the extra confusion-matrix row, removes GT void/ignore rows before IoU, and averages over fixed valid class ids 0..18.",
            "- SQ denominator is 19, not 20.",
            "",
            "AQ:",
            "- AQ is not a 19-class mIoU. It is the STQ association term over non-crowd thing tubes.",
            "- The actual audit metric masks GT void/ignore before AQ tube area, prediction tube area, intersection, and denominator accounting.",
            "- Thus GT void/ignore pixels do not create valid AQ tube statistics in this run.",
            "",
            "Selection:",
            "- For each RAFT combo, best checkpoint is selected by max STQ.",
            "- STQ, SQ, and AQ are always reported from the same row.",
            "- The extra best-AQ legal-combo file also reports STQ/SQ/AQ from the same row.",
        ])
        + "\n",
        encoding="utf-8",
    )

    print(f"b3_root={ROOT}")
    print(f"inputs_record={ROOT / 'records' / 'inputs_resolved.tsv'}")
    print(f"raft_weights_record={ROOT / 'records' / 'raft_allowed_weights_sha256.tsv'}")
    print(f"metric_note={metric_note}")


if __name__ == "__main__":
    main()
