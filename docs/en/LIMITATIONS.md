> **Current V7 workflow:** see [V7 reproduction](V7_REPRODUCTION.md). Historical V6 information is preserved below.

# Research and reproduction limitations

## Dataset independence

Exact image membership was checked for registered datasets.

Complete patient-level independence has not been established
for all evaluation datasets.

The final Anatomy MIX configuration references a validation
membership containing five TEST212 and six TEST515 images.

The precise effect on method selection or optimization
is not established.

This overlap is not evidence of neural-network training overlap.
It is particularly relevant to localization and zone evaluation.

## Reference annotations

TEST289 annotations are not independently expert verified.

Positive anatomical zone references in TEST515 are limited.

TEST50 is an anatomy evaluation subset and is not an
additional independent diagnostic test.

## Interpretation of results

TEST212 is the primary evaluation.
TEST289 is exploratory.
TEST515 is retrospective.

Pooled datasets are not additional independent experiments.

The diagnostic metrics describe the evaluated datasets
and do not establish clinical diagnostic performance.

## Reproduction scope

Verified locally:

- Registered dataset reconstruction.
- Selected weight package integrity.
- Physical restoration of the SYSTEM weight group.
- Diagnostic metric recalculation for seven datasets.
- Previous local system startup and inference regression checks.

Not fully verified:

- Original preprocessing for all reconstructed images.
- Historical training-program and dataset bindings.
- Compatibility of all reconstructed training datasets with loaders.
- Complete historical retraining and optimization.
- Complete inference execution from a clean GitHub clone.
- Full functional testing of the final application.

## Availability and redistribution

Original datasets remain subject to their source conditions.

External availability of model weights and supplemental
packages is not established.

Redistribution permissions and privacy requirements
must be reviewed before publication.

## Clinical use

The project is a research prototype.
Clinical validation has not been completed.
