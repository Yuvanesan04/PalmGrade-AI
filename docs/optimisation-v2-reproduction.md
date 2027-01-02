# Optimisation v2 reproduction

This isolated experiment leaves the dashboard, original checkpoints, validator and split manifests unchanged. Supply the original files in runs/<architecture>/best.h5 and runs/validator_v1/best.h5 using the project's model download instructions. Fixed images must be present under Dataset/Images.

## Environment

The recorded run uses Windows, Python 3.10, TensorFlow 2.10.1, CUDA 11.2 and cuDNN 8.1 on an RTX 3050 Laptop GPU. Native Windows TensorFlow GPU support ends with 2.10. Install the matching NVIDIA libraries and put their DLL directories on PATH before starting Python.

    py -3.10 -m venv .venv-opt-v2
    .\.venv-opt-v2\Scripts\python.exe -m pip install -r requirements-optimisation-v2.txt

Use the same environment for every command. Set the work directory to a drive with enough free space for optimizer state and checkpoints. Preserve it alongside the results.

    $py = ".\.venv-opt-v2\Scripts\python.exe"
    $work = "D:\PalmGrade-optimisation-v2\runs"
    $env:PALMGRADE_OPT_V2_RESULTS = "D:\PalmGrade-optimisation-v2\results"
    & $py scripts/opt_v2_integrity.py snapshot
    & $py scripts/opt_v2_diagnose.py
    & $py scripts/opt_v2_onnx_parity.py --workdir "$work\onnx"
    & $py scripts/opt_v2_run.py --workdir $work
    & $py scripts/opt_v2_evaluate.py lock --workdir $work
    & $py scripts/opt_v2_evaluate.py evaluate --workdir $work
    & $py scripts/opt_v2_pipeline_eval.py --workdir $work
    & $py scripts/opt_v2_robustness.py --workdir $work
    & $py scripts/opt_v2_latency.py --workdir $work
    & $py scripts/opt_v2_performance.py --workdir $work
    & $py scripts/opt_v2_paired_analysis.py
    & $py scripts/opt_v2_report.py
    & $py scripts/opt_v2_integrity.py verify
    & $py scripts/opt_v2_verify.py --workdir $work
    & $py -m unittest discover -s tests -p test_optimisation_v2.py -v

The commands refuse to overwrite locked or final results. Choose fresh work and results directories for a new study. Restarting the training runner resumes from the latest epoch checkpoint, including optimizer state. The complete.json files identify the best epoch and weight checksum. Corresponding weight files are in the named trial directory under the work directory. They are not automatically committed or deployed. GPU kernels may introduce small nondeterministic differences across machines.

## Protocol

The original training split supplies all gradients and class weights. The fixed validation groups are divided deterministically into selection, calibration and audit roles. Selection chooses epochs, configurations and ensemble weights. Calibration fits one temperature and a 90th-percentile entropy cutoff. The audit and test sets are evaluated after the lock. The original checkpoints already used the historical full validation split, which limits the independence of these roles. The fixed independent image collection is evaluated after locking and has no verified ripeness labels.

The initial trial is a short warm-started control. Individual changes are compared with that control. Up to three non-conflicting factors exceeding its selection macro F1 by 0.001 are combined. The combined setting is also tried on the other two architectures. Selection ranks by macro F1, then NLL. Equal and regularized NLL-fitted weighted probability ensembles are compared with single models. All test metrics and robustness observations are reporting-only.

The unchanged binary validator uses its original threshold. The experimental entropy rule is separate from the public dashboard's confidence rule. Original ONNX parity is checked for the deployed ResNet50 graph. Temporary ONNX exports provide the same comparison for all three original graders.

All models accept RGB float32 in 0–255, with model-specific normalization inside the graph. The v2 training data uses TensorFlow JPEG decoding and antialiased resizing. External image evaluation uses EXIF-aware PIL bilinear resize, following the prior independent study.

## Saved checkpoints

The study's trial checkpoints are stored outside Git in the work directory.
Each trial's complete.json records the selected epoch and SHA-256. The
checkpoint_bundle.json file identifies the separately saved selected-weight
archive and its checksum. Extract its runs/ entries into the work directory
and retain the original model checkpoints. The archive also contains the lock
and selected trial configurations for reference. The full trial directory
contains optimizer states for resumption.

To create a selected-weight archive for another run, choose a new archive path
and run opt_v2_bundle.py with --workdir and --archive. Preserve the original
study's bundle and verification files.
