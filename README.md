# Actual-Run Evidence Package for KITTI-STEP Experiments

This repository is a compact reproducibility package created from the code and
records actually used in the recorded runs. The original uploaded key-code
archives are not treated as the final source of truth here because some files in
those archives may have been superseded by later fixes during the run.

This package supports reproducibility checks and "as much as possible" evidence
review. It is not an absolute proof of all possible provenance.

## Four Code Packages

The four folders under `code_packages/` each contain 19 files selected from the
actual run directories, 76 files total.

- `01_cloud_training_actual_run`: Panoptic-DeepLab train-only cloud training
  config, launch script, and checkpoint / TFRecord / config audit records.
- `02_b1_ioutracker_actual_run`: actual B1 export and IoUTracker evaluation
  scripts, audited metric, tracker code, and final B1 result records.
- `03_b3_raft_actual_run`: actual B3 + RAFT flow/evaluation scripts, RAFT core
  files used by the run, audited metric, and final B3 result records.
- `04_tracknet_waft_a2_dav2_zeroshot_actual_run`: actual TrackNet + WAFT
  A2-dav2-zeroshot scripts, patched WAFT runtime files used by this run,
  audited metric, and final TrackNet result records.

The same folders are packed as:

- `01_cloud_training_actual_run.tar.gz`
- `02_b1_ioutracker_actual_run.tar.gz`
- `03_b3_raft_actual_run.tar.gz`
- `04_tracknet_waft_a2_dav2_zeroshot_actual_run.tar.gz`

Package SHA256 values are saved in:

- `records/code_package_tar_sha256.tsv`
- `records/actual_run_code_files_sha256.tsv`

## Download Sources

Large datasets and model weights are not committed here. Official URLs and hash
records are saved under `download_sources/`.

Included source records cover:

- KITTI-STEP annotations and KITTI tracking images.
- KITTI Flow 2015 / Scene Flow 2015 official archives.
- Panoptic-DeepLab initial `ckpt-60000` archive.
- RAFT official `models.zip` and all five RAFT `.pth` files.
- WAFT official model zoo A2 archive and A2-dav2-zeroshot weight.
- The locally downloaded final five Panoptic-DeepLab checkpoints.

## Result Summary

Selected result rows are saved in:

- `results_summary/selected_results.tsv`

Full result tables copied from the actual run directories are also saved under
`results_summary/`.

Selection rule: take the maximum STQ row and use SQ/AQ from the same row.

## Metric Notes

- KITTI-STEP SQ/IoU is evaluated over 19 valid semantic classes.
- GT void/ignore pixels are masked and are not averaged as a 20th class.
- AQ uses the audited STQ association logic with GT void/ignore masked before
  tube area, prediction area, intersection, and denominator accounting.
- RAFT clean combinations in the B3 run are limited to:
  default large model + `raft-chairs.pth`, default large model +
  `raft-things.pth`, and small model + `raft-small.pth` + `--small`.
- TrackNet + WAFT uses `waftv2-ckpts/dav2/zero-shot.pth`.

## GitHub Authentication

This directory is ready to become a public GitHub repository, but creating and
pushing it requires GitHub account authentication. Use GitHub CLI browser/device
login or an SSH key already added to the target account.
