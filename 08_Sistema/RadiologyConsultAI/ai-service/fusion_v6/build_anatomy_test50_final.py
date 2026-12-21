from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import re
import zipfile

EXP = Path(__file__).resolve().parent

ZIP = Path.home() / "Downloads" / "v5_test.v1i.yolov8.zip"

IMPORT_MANIFEST = (
    EXP / "results/anatomy_test50_roboflow_import_v1/"
    "test50_import_manifest.csv"
)

V5_SPLITS = EXP / "data/splits/classification_v5_mixed_v2"

ANATOMY_MANIFEST = (
    EXP / "data/anatomy_segmentation_v5_final/"
    "source_manifest.csv"
)

OUT = EXP / "data/anatomy_segmentation_test_v1"
TEMP = EXP / "data/anatomy_segmentation_test_v1_BUILDING"

EXPECTED_NAMES = ["Distal", "Proximal", "Shaft"]


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm(value):
    return str(value or "").strip().lower()


def sha_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def validate_polygons(text):
    counts = Counter()

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if not lines:
        raise RuntimeError("Tuscia anotacija")

    for line in lines:
        parts = line.split()

        if len(parts) < 7 or len(parts) % 2 != 1:
            raise RuntimeError("Netinkamas poligono formatas")

        cls = int(parts[0])
        coords = [float(x) for x in parts[1:]]

        if cls not in (0, 1, 2):
            raise RuntimeError(f"Netinkama klase: {cls}")

        if not all(
            math.isfinite(x) and 0 <= x <= 1
            for x in coords
        ):
            raise RuntimeError("Netinkamos koordinates")

        points = list(zip(coords[::2], coords[1::2]))

        area = abs(sum(
            points[i][0] * points[(i + 1) % len(points)][1]
            - points[(i + 1) % len(points)][0] * points[i][1]
            for i in range(len(points))
        )) / 2

        if area <= 1e-10:
            raise RuntimeError("Nulinio ploto poligonas")

        counts[cls] += 1

    return counts


def patient(value):
    p = norm(value)

    if p in ("", "unknown", "none", "null", "nan", "-", "n/a"):
        return ""

    return p


print("=" * 90)
print("V5 ANATOMIJOS TEST50 - GALUTINIO RINKINIO KURIMAS")
print("=" * 90)

if OUT.exists() or TEMP.exists():
    raise RuntimeError(
        "TEST50 arba BUILDING katalogas jau egzistuoja. "
        "Duomenu neperrasome."
    )

if not ZIP.is_file():
    raise FileNotFoundError(ZIP)

original = read_csv(IMPORT_MANIFEST)

if len(original) != 50:
    raise RuntimeError("Importo manifeste turi buti 50 irasu")

by_sha = {}

for row in original:
    sha = norm(row["sha256"])

    if sha in by_sha:
        raise RuntimeError("Pasikartojantis SHA manifeste")

    by_sha[sha] = row

test515 = read_csv(V5_SPLITS / "test.csv")

test515_sha = {
    norm(r["sha256"])
    for r in test515
}

classification_trainval = (
    read_csv(V5_SPLITS / "train.csv")
    + read_csv(V5_SPLITS / "val.csv")
)

classification_trainval_sha = {
    norm(r["sha256"])
    for r in classification_trainval
}

classification_trainval_patients = {
    patient(r.get("patient_group"))
    for r in classification_trainval
}

classification_trainval_patients.discard("")

anatomy = read_csv(ANATOMY_MANIFEST)

anatomy_trainval_sha = {
    norm(r["original_sha256"])
    for r in anatomy
    if norm(r["split"]) in ("train", "val")
}

anatomy_trainval_patients = {
    patient(r.get("patient_group"))
    for r in anatomy
    if norm(r["split"]) in ("train", "val")
}

anatomy_trainval_patients.discard("")

anatomy_all_sha = {
    norm(r["original_sha256"])
    for r in anatomy
}

if len(test515_sha) != 515:
    raise RuntimeError("TEST515 pasikeite")

if len(anatomy) != 564:
    raise RuntimeError("V5 anatomijos manifestas pasikeite")

print("\n1. ROBOFLOW EKSPORTO SUSIEJIMAS")
print("-" * 90)

records = {}

with zipfile.ZipFile(ZIP) as z:

    bad = z.testzip()

    if bad:
        raise RuntimeError("Sugadintas ZIP: " + bad)

    names = set(z.namelist())

    yaml_files = [
        n for n in names
        if Path(n).name == "data.yaml"
    ]

    if len(yaml_files) != 1:
        raise RuntimeError("Nerastas vienintelis data.yaml")

    import yaml

    config = yaml.safe_load(z.read(yaml_files[0]))

    if config.get("names") != EXPECTED_NAMES:
        raise RuntimeError(
            "Netinkama klasiu tvarka: "
            + str(config.get("names"))
        )

    image_names = sorted(
        n for n in names
        if re.search(
            r"(^|/)(train|valid|val|test)/images/"
            r"[^/]+\.(jpg|jpeg|png)$",
            n,
            re.I
        )
    )

    if len(image_names) != 50:
        raise RuntimeError(
            f"Roboflow eksportavo {len(image_names)} vaizdu"
        )

    for image_name in image_names:

        filename = Path(image_name).name

        match = re.search(
            r"([0-9a-f]{64})",
            filename,
            re.I
        )

        if not match:
            raise RuntimeError(
                "Neatpazintas originalus SHA: " + filename
            )

        sha = match.group(1).lower()

        if sha not in by_sha:
            raise RuntimeError(
                "Nezinomas TEST50 vaizdas: " + sha
            )

        if sha in records:
            raise RuntimeError(
                "Pasikartojantis Roboflow vaizdas: " + sha
            )

        label_name = image_name.replace(
            "/images/", "/labels/"
        ).rsplit(".", 1)[0] + ".txt"

        if label_name not in names:
            raise RuntimeError(
                "Truksta anotacijos: " + label_name
            )

        label_text = z.read(label_name).decode("utf-8-sig")

        counts = validate_polygons(label_text)

        records[sha] = {
            "image_bytes": z.read(image_name),
            "image_extension": Path(image_name).suffix.lower(),
            "label_text": label_text,
            "polygons": sum(counts.values()),
            "class_counts": counts,
            "roboflow_filename": filename
        }

if len(records) != 50:
    raise RuntimeError("Nesusieti visi TEST50 vaizdai")

print("Susieti vaizdai:", len(records))

print("\n2. TEST APSAUGOS PATIKROS")
print("-" * 90)

for sha, row in by_sha.items():

    if sha not in test515_sha:
        raise RuntimeError(
            "Vaizdas nepriklauso TEST515: " + sha
        )

    if sha in classification_trainval_sha:
        raise RuntimeError(
            "Klasifikavimo TRAIN/VAL sutapimas: " + sha
        )

    if sha in anatomy_trainval_sha:
        raise RuntimeError(
            "Anatomijos TRAIN/VAL sutapimas: " + sha
        )

    if sha in anatomy_all_sha:
        raise RuntimeError(
            "TEST50 vaizdas jau turi anatomijos kauke: " + sha
        )

    p = patient(row.get("patient_group"))

    if not p:
        raise RuntimeError(
            "Nezinomas TEST50 pacientas: " + sha
        )

    if p in classification_trainval_patients:
        raise RuntimeError(
            "Klasifikavimo paciento sutapimas: " + sha
        )

    if p in anatomy_trainval_patients:
        raise RuntimeError(
            "Anatomijos paciento sutapimas: " + sha
        )

print("TEST515 priklausomybe: PASS")
print("TRAIN/VAL SHA sutapimai: 0")
print("TRAIN/VAL zinomu pacientu sutapimai: 0")
print("Esamos anatomijos kaukiu dubliavimas: 0")

print("\n3. GALUTINIO RINKINIO KURIMAS")
print("-" * 90)

TEMP.mkdir(parents=True, exist_ok=False)

try:
    (TEMP / "images/test").mkdir(parents=True)
    (TEMP / "labels/test").mkdir(parents=True)

    manifest = []
    stats = Counter()
    patients = set()

    for sha in sorted(records):

        record = records[sha]
        source = by_sha[sha]

        extension = record["image_extension"]

        image_name = sha + extension
        label_name = sha + ".txt"

        target_image = TEMP / "images/test" / image_name
        target_label = TEMP / "labels/test" / label_name

        target_image.write_bytes(
            record["image_bytes"]
        )

        target_label.write_text(
            record["label_text"],
            encoding="utf-8"
        )

        p = patient(source["patient_group"])
        patients.add(p)

        stats["images"] += 1
        stats["polygons"] += record["polygons"]

        for cls, count in record["class_counts"].items():
            stats[f"class_{cls}"] += count

        manifest.append({
            "review_id": source["review_id"],
            "original_sha256": sha,
            "exported_sha256": hashlib.sha256(
                record["image_bytes"]
            ).hexdigest(),
            "class_id": source["class_id"],
            "region": source["region"],
            "patient_group": source["patient_group"],
            "previous_split": source["previous_split"],
            "split": "test",
            "polygon_count": record["polygons"],
            "original_image_path": source["original_image_path"],
            "image_path": str(
                OUT / "images/test" / image_name
            ),
            "annotation_path": str(
                OUT / "labels/test" / label_name
            ),
            "roboflow_filename": record["roboflow_filename"]
        })

    if stats["images"] != 50:
        raise RuntimeError("Netinkamas TEST vaizdu skaicius")

    if len(patients) != 30:
        raise RuntimeError(
            "Netiketas unikaliu pacientu skaicius"
        )

    with (TEMP / "source_manifest.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(manifest[0].keys())
        )

        writer.writeheader()
        writer.writerows(manifest)

    yaml_text = f"""path: '{OUT.as_posix()}'
test: images/test

names:
  0: Distal
  1: Proximal
  2: Shaft
"""

    (TEMP / "data.yaml").write_text(
        yaml_text,
        encoding="utf-8"
    )

    summary = {
        "dataset": "anatomy_segmentation_test_v1",
        "images": stats["images"],
        "unique_patients": len(patients),
        "polygons": stats["polygons"],
        "class_polygons": {
            "Distal": stats["class_0"],
            "Proximal": stats["class_1"],
            "Shaft": stats["class_2"]
        },
        "split": "TEST_ONLY",
        "source": "V5_TEST515",
        "training_allowed": False,
        "validation_for_tuning_allowed": False,
        "historical_v3_exposure": True,
        "fully_independent_of_previous_models": False,
        "roboflow_zip_sha256": sha_file(ZIP),
        "limitations": [
            "V3 TRAIN/VALID historical exposure",
            "Visual near-duplicate thresholds do not exclude every possible duplicate",
            "Manual annotation geometry still requires visual quality assessment",
            "Full historical independence is not established"
        ]
    }

    (TEMP / "audit_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    TEMP.rename(OUT)

except Exception:
    print("KLAIDA. BUILDING katalogas:", TEMP)
    raise

print("\n" + "=" * 90)
print("V5 ANATOMIJOS TEST50 RINKINYS PARUOSTAS")
print("=" * 90)

print("TEST vaizdai:", stats["images"])
print("Unikalus pacientai:", len(patients))
print("Segmentavimo poligonai:", stats["polygons"])

print("\nPoligonai pagal klases:")
print("Distal:", stats["class_0"])
print("Proximal:", stats["class_1"])
print("Shaft:", stats["class_2"])

print("\nRinkinys:", OUT)
print("Konfiguracija:", OUT / "data.yaml")
print("Manifestas:", OUT / "source_manifest.csv")

print("\nV5 TRAIN/VALID/TEST515 nepakeisti.")
print("GPU nenaudotas.")

print("=" * 90)
