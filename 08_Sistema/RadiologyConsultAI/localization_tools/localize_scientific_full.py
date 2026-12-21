import json
import re
import hashlib
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime
from collections import Counter

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "localization_tools"
WEB = APP / "RadiologyConsultAI.Web"

PACKS = {}

PACKS["research-dashboard.js"] = """
Classification models
Fracture detection
Comparison of the previous and new methods
Primary test dataset: 106 fracture images and 106 non-fracture images.
Additional exploratory testing. Results depend on the data sources.
Combined TEST212 and TEST289 dataset. This is not an additional independent test.
Retrospective evaluation. Complete data independence has not been confirmed.
Sensitivity analysis subset of TEST515 after removing one image.
Combined results of TEST212, TEST289 and TEST515. This is not a fourth independent test.
Sensitivity analysis of the combined results using TEST514 instead of TEST515.
Group
With fracture
Without fracture
Balanced accuracy
Failed to load ${path}
Table not found: ${id}
Neural network architectures
Documented method variants
V6 model instances
Original image files
Dataset versions
Component methods
Zone determination algorithms
Classification architectures
Documented methods
Detection architectures
Fusion methods
Selected fusion method
Segmentation architecture
V6 segmentation models
Selected method
Documented CAM methods
V6 CAM architecture
Model instances
Selected zone determination method
Shared fracture images
Shared non-fracture images
Combined TEST cohort
Missed fractures (FN)
Research prototype
Confirmation of independence
Required
Physician review
Images in the selected TEST dataset
Classification accuracy
Confusion matrix
Diagnostic metrics
DenseNet161, Grad-CAM, YOLO and Faster R-CNN. Development of the initial classification and localization methodology.
Dataset cleaning, anatomical zone segmentation and development of an integrated solution.
Extension of the independent study and analysis of DenseNet161 training strategies.
Experiments with heterogeneous classifiers and different detection architectures.
Dataset expansion, model training and refinement of anatomical segmentation.
Component ensembles, fusion of Grad-CAM methods and final integrated evaluation.
Data collection
Five original data sources.
Analysis of image suitability, annotations and anatomical zones.
Data audit
SHA256 duplicate and patient overlap checks.
Model training
Experiments with individual architectures and hyperparameters.
Method fusion
Classification, detection, anatomy and CAM ensembles.
Testing of the fixed configuration and error analysis.
Binary classification accuracy
Final four-class classification accuracy
Correct zone across all fracture cases
Zone accuracy among correctly detected fractures
Scope of the study
Training configuration records
Unique configuration SHA256 hashes
Diagnostic results of the final method
Comparison of the previous and new methods
Main contribution of the study
Evaluation principle
Architecture of the integrated method
Search table...
Search table
Filter group
<option value="">All groups</option>
Loading results...
Classifier comparison
Comparison of V4 and V5
Results by anatomical zone
Detection evaluation
Results of detectors and MIX methods
Component contribution analysis
Comparison of segmentation methods
Comparison of Grad-CAM methods
Contribution of anatomical constraints
Comparison of anatomical constraints
Anatomical zone determination methods
Zone results by data source
Component execution time
Results of all TEST datasets
Paired comparison principle
Architecture comparison
Paired method comparison
Statistical comparison
Error structure of positive cases
Errors by data source
Relationship between classification scores and errors
Localization of false-negative cases
Structure of observed errors
${manifest.tables.length} tables ·
Error loading research data:
"""

PACKS["research-datasets.js"] = """
Quality control
Cleaned MURA
Fracture YOLO V2 without implants
Expanded detection dataset
Anatomical segmentation test dataset
<span class="ds-badge old">Initial study</span>
<span class="ds-badge new">New study</span>
Research stage
Total
Main sources
Dataset versions
Unique images by SHA256
Data preparation methodology
From original radiographs to neural network evaluation
Original data sources
Humeral radiographs
Duplicate and quality checks
Models and integrated method
Main expanded datasets
Classification, detection and segmentation dataset sizes
Images from different tasks and dataset versions may overlap. The total number of unique radiographs will be reported after a comprehensive inventory audit.
Upper-limb radiographs. The local XR_HUMERUS directory contains 1,560 images.
Fracture classification and localization. Substantial overlap with MURA.
Pediatric humeral fracture data. Original TRAIN and VALID images are counted.
Additional radiograph source and exploratory evaluation.
Additional data from various anatomical regions. Expansion of the V5 datasets.
Original image volume
Five main sources
Unique SHA256 hashes
Original datasets
Size of the original data sources
Image counts in the initial local datasets and original archives
Data source statistics
Original dataset sizes and their purpose in the study
Original images
Use and characteristics
<strong>Total</strong>
Combined size of the five sources
103,307 is the number of images in the original sources.
This is not the number of individually reviewed, training-used
or mutually unique radiographs.
V3 data registry
Consolidation of data from three sources using SHA256
Primary source
Unique SHA256 hashes in the registry
Data selection and protection
Audit of documented experimental manifests
Interim SHA256 statistics for distinct images
Unidentified source
The manifest audit is preliminary. Different image
transformations may have different SHA256 hashes.
The total number of original radiographs actually used
has not yet been confirmed.
Roboflow is used for data annotation and preparation.
It is not an additional source of original radiographs.
Classification V5 – class distribution
Training and validation data of the refined dataset
Without fracture
With fracture
Radiographs
Fracture bounding boxes
Detection V5 – dataset composition
Image and fracture localization annotation counts
The table shows the sizes of the prepared datasets. Subsets used to train individual models may be smaller.
dataset evolution
Comparison of documented dataset version sizes
Detailed dataset statistics
Roboflow anatomy
Registry records
MURA fractures
PediaSHF anatomy
Annotation methods
Data prepared for different neural network tasks
Task
Class label
Fracture / no fracture
Fracture region localization
Polygons and masks
Delineation of anatomical zones
Roboflow anatomical segmentation
Anatomical polygon statistics
Number of polygons
Dataset prepared for anatomical segmentation evaluation
Unique patients
The dataset is not used for new training or hyperparameter selection. Historical exposure of V3 models to these data has been identified.
Model test datasets
Test subsets documented in individual dataset versions
Structure of Full Fusion V6 evaluation populations
Primary evaluation of the integrated method
Sensitivity analysis subset of TEST515
Combined descriptive evaluation population
Sensitivity analysis of the combined population
Combined test datasets are not additional independent experiments. Their image counts are not added together as separate unique data.
Data quality and independence
Data control procedures applied in the study
Identification of exact image duplicates
Search for visually similar images
Patient identifiers
Patient overlap checks
Annotation audit
Quality control of bounding boxes and anatomical masks
Data provenance registries
Traceability of datasets and annotations
Medical consultations
Physician contribution to the study
The absence of exact duplicates does not by itself establish complete patient-level or data independence.
"""

PACKS["research-info.js"] = """
Accuracy
Proportion of correctly classified cases.
A higher value is better, but the metric depends on class distribution.
Sensitivity
Proportion of actual fractures that were correctly detected.
Higher sensitivity means fewer missed fractures.
Specificity
Proportion of non-fracture images that were correctly classified.
Higher specificity means fewer false-positive results.
Proportion of positive predictions that are actually correct.
The metric also depends on fracture prevalence in the evaluated dataset.
Harmonic mean of precision and sensitivity.
A higher value indicates a better balance between the two metrics.
Balanced accuracy
Mean of the recognition rates of both classes.
Useful when the class distribution is imbalanced.
The ability of a model to distinguish positive and negative cases across decision thresholds.
1 indicates perfect discrimination, while 0.5 corresponds to random ranking.
Summary measure of the precision–recall curve.
A higher value is better. The proportion of positive cases should be considered when comparing datasets.
Brier score
Squared error of predicted probabilities.
A lower value is better. Zero indicates perfect binary probability predictions.
A binary classification quality metric using all four elements of the confusion matrix.
Values range from −1 to 1. A higher value is better.
The boundary at which a classification score is converted into a binary decision.
p ≥ threshold → positive class
Lowering the threshold generally increases sensitivity but may reduce specificity.
0 indicates no overlap between regions, while 1 indicates complete overlap.
Mean object detection AP using an IoU matching criterion of 0.50.
Evaluates detection performance and candidate ranking.
Object detection AP using a stricter IoU criterion.
Requires more accurate localization than mAP50.
Mean AP across ten IoU thresholds.
Evaluates detection performance across different localization accuracy requirements.
Overlap between predicted and reference segmentation masks.
A higher value indicates better mask overlap.
Mean overlap of the highest-ranked detection candidate with the reference.
The first-ranked candidate is evaluated rather than the best candidate selected using the known reference.
Mean IoU of the best candidate selected using the known reference.
Mean of the maximum candidate IoU values
Theoretical candidate potential. This is not a practically available selection algorithm.
An existing fracture is correctly identified.
Reference = 1, prediction = 1
True-positive result.
The absence of a fracture is correctly identified.
Reference = 0, prediction = 0
True-negative result.
A fracture is incorrectly identified.
Reference = 0, prediction = 1
False-positive result.
An existing fracture is missed.
Reference = 1, prediction = 0
False-negative result.
Threshold determination
Model weights
Score fusion
Architecture balancing
Initial candidate threshold
Number of candidates per model
Anatomy before fusion
Anatomy after fusion
Initial correction coefficient
Final correction coefficient
Selection rule
Anatomical correction
Output
OOF results
Top-${k} localization success
Proportion of cases in which at least one of the first ${k} candidates meets the IoU criterion.
A higher value indicates greater localization candidate potential.
Show explanation
${esc(key)} – explanation
Selected for Full Fusion V6
Experimental comparison variant
"""

PACKS["research-methods.js"] = """
Neural network architectures
Zone determination
Metrics glossary
Threshold determination method
Model weights
Confidence score fusion
Architecture balancing
Initial candidate threshold
Number of candidates per model
Region fusion IoU threshold
Anatomy before fusion
Anatomy after fusion
Initial anatomical feature
Final anatomical feature
Initial correction algorithm
Final correction algorithm
Initial correction coefficient
Final correction coefficient
Mask selection rule
Legacy configuration
Anatomical correction
Number of points per map
Minimum distance between points
Candidate ranking
Maximum number of candidates
OOF evaluation results
Two-model fusion
Uncalibrated scores
Fusion of RAW and Beta scores
Heatmap
Ranked localization points
Model consensus
Primary model rule
Solo rule
No selection rule
Failed to load the method catalog.
Models
PRE anatomy
POST anatomy
Selection rule
Description
Output
Experimental variants documented in the configurations
Anatomical zone determination methods
Fusion of detection, anatomy and CAM information
Final Full Fusion V6 zone determination algorithm
Proportion of correct predictions. (TP + TN) / N.
Proportion of correctly detected positive cases. TP / (TP + FN).
Proportion of correctly identified negative cases. TN / (TN + FP).
Precision of positive predictions
Proportion of correct positive predictions. TP / (TP + FP).
Harmonic mean of sensitivity and precision.
The ability of a model to distinguish classes across thresholds.
Summary measure of the precision–recall curve.
Brier score
Mean squared error between predicted probabilities and actual binary values. Lower is better.
Ratio of the intersection area to the union area of two regions.
Object detection metric using an IoU criterion of 0.50.
A stricter object detection evaluation criterion.
Mean AP across multiple IoU thresholds
Segmentation mask overlap. 2|A ∩ B| / (|A| + |B|).
The highest-ranked candidate is evaluated.
Evaluates whether at least one of the three candidates meets the criterion.
Evaluates whether at least one of the five candidates meets the criterion.
Theoretical candidate potential
Best candidate selected using the known reference. Not a practical selection algorithm.
Out-of-fold evaluation
Predictions for the evaluation subset that was not used to train the corresponding fusion stage.
Evaluation metrics glossary
Explanations of the main metrics used in the study
Classification result notation
Binary classification confusion matrix
Notation
Correctly identified fracture
Correctly identified absence of fracture
Incorrectly identified fracture
Missed existing fracture
Final Full Fusion V6 architecture
Four components and integrated zone determination
8 models
4 models
3 models
Component methods
Four method groups
Zone algorithms
Anatomical localization variants
Component and zone methods
Final Full Fusion V6 composition
Loading architecture catalog...
"""

EXPECTED = {
    "research-dashboard.js": 105,
    "research-datasets.js": 106,
    "research-info.js": 75,
    "research-methods.js": 89
}

ANCHORS = {
    "research-dashboard.js": (
        "Klasifikavimo modeliai",
        "Tyrimo duomenų įkėlimo klaida:"
    ),
    "research-datasets.js": (
        "Kokybės kontrolė",
        "Tikslių dublikatų nebuvimas savaime neįrodo visiško pacientų ar duomenų nepriklausomumo."
    ),
    "research-info.js": (
        "Tikslumas (Accuracy)",
        "Eksperimentinis palyginimo variantas"
    ),
    "research-methods.js": (
        "Neuroninių tinklų architektūros",
        "Įkeliamas architektūrų katalogas..."
    )
}

def norm(value):
    return " ".join(value.split())

def read_resources(tree):
    items = tree.getroot().findall("data")
    result = {
        x.attrib["name"]: x.findtext("value", "")
        for x in items
    }
    assert len(result) == len(items), "Duplicate resource keys"
    return result

def add_resource(tree, key, value):
    element = ET.SubElement(
        tree.getroot(),
        "data",
        {
            "name": key,
            "{http://www.w3.org/XML/1998/namespace}space":
                "preserve"
        }
    )
    ET.SubElement(element, "value").text = value

source_file = TOOLS / "remaining_scientific_untranslated.json"

rows = json.loads(
    source_file.read_text(encoding="utf-8-sig")
)

assert len(rows) == 375, "Unexpected candidate count"

lt_file = WEB / "Resources/SharedResource.lt-LT.resx"
en_file = WEB / "Resources/SharedResource.en-US.resx"

lt_tree = ET.parse(lt_file)
en_tree = ET.parse(en_file)

lt = read_resources(lt_tree)
en = read_resources(en_tree)

assert set(lt) == set(en), "Initial resource parity failed"

resolved = []
pending = {}
module_counts = Counter()

# Validate all translations before changing any files.

for module, expected in EXPECTED.items():

    candidates = [
        row for row in rows
        if Path(row["file"]).name == module
    ]

    translations = [
        line.strip()
        for line in PACKS[module].strip().splitlines()
        if line.strip()
    ]

    assert len(candidates) == expected, (
        f"{module}: unexpected source count"
    )

    assert len(translations) == expected, (
        f"{module}: expected {expected} translations, "
        f"found {len(translations)}"
    )

    assert candidates[0]["text"] == ANCHORS[module][0]
    assert candidates[-1]["text"] == ANCHORS[module][1]

    js_file = WEB / "wwwroot/js" / module
    js_text = js_file.read_text(encoding="utf-8-sig")

    for index, (row, english) in enumerate(
        zip(candidates, translations), start=1
    ):
        lithuanian = row["text"]

        assert lithuanian in js_text, (
            f"{module}:{index}: source text not found"
        )

        assert Counter(
            re.findall(r"\$\{[^}]+\}", lithuanian)
        ) == Counter(
            re.findall(r"\$\{[^}]+\}", english)
        ), f"{module}:{index}: dynamic variable mismatch"

        assert re.findall(
            r"</?[A-Za-z][^>]*>", lithuanian
        ) == re.findall(
            r"</?[A-Za-z][^>]*>", english
        ), f"{module}:{index}: HTML structure mismatch"

        normalized = norm(lithuanian)

        if normalized in pending:
            assert pending[normalized] == english, (
                f"Conflicting translation: {lithuanian}"
            )

        pending[normalized] = english

        resolved.append({
            "file": module,
            "index": index,
            "lt": lithuanian,
            "en": english,
            "context": row.get("context", "")
        })

        module_counts[module] += 1

assert len(resolved) == 375

# Save a reviewable translation registry.

registry = TOOLS / "scientific_translations_resolved.json"

registry.write_text(
    json.dumps(resolved, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

backup = TOOLS / "backups" / (
    "scientific_full_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup.mkdir(parents=True, exist_ok=False)

for path in (lt_file, en_file):
    shutil.copy2(path, backup / path.name)

added = 0
reused = 0

for row in resolved:

    lithuanian = row["lt"]
    english = row["en"]

    matches = [
        key for key, value in lt.items()
        if norm(value) == norm(lithuanian)
        and norm(en[key]) == norm(english)
    ]

    if matches:
        row["resource_key"] = matches[0]
        reused += 1
        continue

    conflicting = [
        key for key, value in lt.items()
        if norm(value) == norm(lithuanian)
        and norm(en[key]) != norm(english)
    ]

    if conflicting:
        raise RuntimeError(
            "Existing translation conflict: " + lithuanian
        )

    key = "Research.Scientific." + hashlib.sha256(
        lithuanian.encode("utf-8")
    ).hexdigest()[:16]

    assert key not in lt, "Resource key collision"

    add_resource(lt_tree, key, lithuanian)
    add_resource(en_tree, key, english)

    lt[key] = lithuanian
    en[key] = english

    row["resource_key"] = key
    added += 1

assert set(lt) == set(en)

try:

    ET.indent(lt_tree, space="  ")
    ET.indent(en_tree, space="  ")

    lt_tree.write(
        lt_file,
        encoding="utf-8",
        xml_declaration=True
    )

    en_tree.write(
        en_file,
        encoding="utf-8",
        xml_declaration=True
    )

    final_lt = read_resources(ET.parse(lt_file))
    final_en = read_resources(ET.parse(en_file))

    assert set(final_lt) == set(final_en)

    for row in resolved:
        key = row["resource_key"]
        assert final_lt[key] == row["lt"]
        assert final_en[key] == row["en"]

    registry.write_text(
        json.dumps(resolved, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

except Exception:

    for path in (lt_file, en_file):
        shutil.copy2(backup / path.name, path)

    raise

print("=" * 60)
print("FULL SCIENTIFIC LOCALIZATION")
print("=" * 60)

for module in EXPECTED:
    print(f"{module}: {module_counts[module]} / {EXPECTED[module]}")

print("-" * 60)
print("Total candidates:", len(resolved))
print("Unique source texts:", len(pending))
print("New resources:", added)
print("Reused resources:", reused)
print("LT resources:", len(final_lt))
print("EN resources:", len(final_en))
print("Dynamic variables: PASS")
print("HTML structure: PASS")
print("Resource parity: PASS")
print("Research JavaScript sources: UNCHANGED")
print("Database: UNCHANGED")
print("Backup:", backup)
print("STATUS: APPLIED")
print("=" * 60)
