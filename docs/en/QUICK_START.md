> **Current V7 workflow:** see [V7 reproduction](V7_REPRODUCTION.md). Historical V6 information is preserved below.

# Quick start

## 1. Obtain the project

    git clone https://github.com/TomashTom/Magistras_Galutinis.git
    cd Magistras_Galutinis

Repository access permissions may be required.

## 2. Recalculate diagnostic metrics

Python 3.12 is the previously tested environment.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install scikit-learn==1.9.1

The following artifacts must be available:

- `reproduce/experiments/diagnostic_predictions/`
- `reproduce/experiments/diagnostic_prediction_manifest.json`

Run:

    .\.venv\Scripts\python.exe reproduce/recalculate_final_metrics.py --output results/recalculated_metrics

The output directory must not already exist.

Expected output:

- diagnostic_metrics.csv
- diagnostic_metrics.json

No GPU or radiographs are required for metric recalculation.

## 3. Reconstruct datasets

See [Datasets](DATASETS.md).

Original source files and supplemental packages must be
obtained according to their access and redistribution conditions.

## 4. Restore pretrained weights

See [Pretrained weights](PRETRAINED_WEIGHTS.md).

The SYSTEM package contains 27 unique weight files.

The complete selected research package contains 102 unique
weight files, including the SYSTEM package.

External package availability remains unresolved.

## 5. Run RadiologyConsultAI

See [System installation](SYSTEM_INSTALLATION.md).

After installing dependencies, configuring SQL Server and
placing verified model weights at their registered locations:

    Set-Location "08_Sistema/RadiologyConsultAI"
    .\Start_System.ps1

To stop:

    .\Stop_System.ps1

These commands require a configured local environment.

## 6. Repeat experiments

See [Experiment reproduction](EXPERIMENT_REPRODUCTION.md).

Full clean-clone inference and historical retraining
have not yet been verified.
