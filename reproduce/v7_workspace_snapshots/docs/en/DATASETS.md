# Datasets and reproducibility

## 1. Original data sources

| Dataset | Download source | License status |
|---|---|---|
| MURA v1.1 | https://aimi.stanford.edu/datasets/mura-msk-xrays | Data-use agreement requires review |
| PediaSHF-DX | https://doi.org/10.6084/m9.figshare.29322869 | License and version require confirmation |
| Mendeley | https://data.mendeley.com/datasets/7m4whn2fcz/1 | Reported CC BY 4.0; upstream rights require review |
| FracAtlas | https://doi.org/10.6084/m9.figshare.22363012 | Reported CC BY 4.0 |
| BoneFract | https://data.mendeley.com/datasets/gv5wrv5fyz | Reported CC BY 4.0; version requires confirmation |

The links identify candidate original releases. Freshly downloaded
archive identity and redistribution permissions remain unverified.

MURA normal/abnormal labels are not equivalent to fracture labels.

For Mendeley, use the original data archive rather than the
augmented dataset. The local inventory contains 957 images,
including 934 exact SHA256 duplicates of MURA images (97.60%).

BoneFract uses the historical outer archive and BoneFract_inner.zip.

## 2. Dataset configuration

| Dataset | Historical local path |
|---|---|
| MURA | `data/raw/MURA-v1.1` |
| PediaSHF | `data/raw/PediaSHF-DX` |
| Mendeley | `data/raw/Mendeley/original_data` |
| FracAtlas | `Magistras_Naujas_Nepriklausomas_Tyrimas/data/external/FracAtlas/extracted/FracAtlas` |
| BoneFract | `Magistras_Naujas_Nepriklausomas_Tyrimas/data/external/BoneFract` |

Copy reproduce/sources.example.json to reproduce/sources.local.json
and configure the five original source locations.

Relative paths are interpreted relative to the configuration file.
Preserve the historical source layout.

## 3. Evaluation datasets

| Dataset | Images | Fracture | No fracture |
|---|---:|---:|---:|
| TEST212 | 212 | 106 | 106 |
| TEST289 | 289 | 63 | 226 |
| TEST501 | 501 | 169 | 332 |
| TEST515 | 515 | 255 | 260 |
| TEST514 | 514 | 254 | 260 |
| TEST1016 | 1016 | 424 | 592 |
| TEST1015 | 1015 | 423 | 592 |

TEST501 combines TEST212 and TEST289.
TEST1016 combines TEST501 and TEST515.
TEST514 excludes one historically exposed positive image.
TEST1015 combines TEST501 and TEST514.

Combined datasets are pooled evaluations, not additional
independent experiments.

TEST50 contains 41 humerus and 9 shoulder radiographs
for anatomy segmentation evaluation.

## 4. Reconstruction commands

Run from the repository root using Python 3.12.
Output directories must not already exist.

These commands require the original datasets and applicable
supplemental packages. PATH_TO_ARTIFACT_SOURCE is a placeholder.

### Diagnostic datasets

    python reproduce/prepare_datasets.py --dataset TEST1016 --sources reproduce/sources.local.json --output results/reconstructed/TEST1016

### Classification datasets

    python reproduce/prepare_classification_datasets.py --dataset ALL --sources reproduce/sources.local.json --supplemental results/reproduction_artifacts/training_supplemental_images --output results/reconstructed/classification

### Detection and anatomy datasets

    python reproduce/prepare_training_datasets.py --dataset ALL --sources reproduce/sources.local.json --supplemental results/reproduction_artifacts/training_supplemental_images --output results/reconstructed/training

### TEST50

    python reproduce/prepare_test50.py --prepared-images results/reproduction_artifacts/test50_prepared_images --output results/reconstructed/TEST50

### Optimization artifacts

    python reproduce/prepare_optimization_artifacts.py --component ALL --source-root PATH_TO_ARTIFACT_SOURCE --output results/reconstructed/optimization

Use --include-caches to include registered optimization caches.

## 5. Supplemental packages

- training_supplemental_images: 339 historical images.
- test50_prepared_images: 50 historical prepared images.

Public distribution of these packages is not established.
Optimization reconstruction requires historical artifacts.

## 6. Verified local reconstruction

| Scope | Result |
|---|---|
| TEST1016 | 1016 images and 804 annotations |
| Classification | 7 versions and 22655 membership records |
| Detection, anatomy and staging | 19 versions and 27400 image membership records |
| Training annotations | 22363 membership records |
| TEST50 | 50 images and 50 annotations |
| Optimization artifacts without caches | 487 artifacts |

Local SHA256 reconstruction checks passed.

## 7. Limitations

- Exact SHA256 separation does not establish patient independence.
- MIX_B optimization: 187 images, zero exact diagnostic TEST matches.
- Shared Fusion V6 validation: 154 images, zero exact TEST matches.
- Anatomy MIX_E references 85 V5 validation images, including
  five TEST212 and six TEST515 images.
- TEST289 reference labels match historical evaluation, but
  expert clinical annotation verification is not established.
- TEST515 positive anatomical zone references are incomplete.
- TEST50 is not a fully independent diagnostic test.
- Original TEST50 preprocessing has not been reproduced.
- Four classifier protected-manifest references remain unresolved.
- Optimization caches and additional dependencies are incomplete.
- Historical loader compatibility requires verification.
- Fresh-download reconstruction has not been verified.
- Dataset and annotation redistribution rights require review.

Historical Full Fusion V6 results remain unchanged.
Clinical validation and authorization for clinical use
are not established.
