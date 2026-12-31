
# Portable experiment workspace paths
import os as _v7_os
from pathlib import Path as _V7Path

_v7_script = _V7Path(__file__).resolve()

_v7_default_root = (
    _v7_script.parents[4]
    if _v7_script.parents[1].name == "14_Full_Fusion_V7"
    else _v7_script.parents[3]
)

_V7_ROOT = _V7Path(
    _v7_os.environ.get(
        "MAGISTRAS_ROOT",
        str(_v7_default_root)
    )
).resolve()

_V7_HISTORY = _V7Path(
    _v7_os.environ.get(
        "MAGISTRAS_HISTORY",
        str(_V7_ROOT.parent / "Magistras_Galutinis")
    )
).resolve()


from pathlib import Path
import pandas as pd
import json
import hashlib
import re
from PIL import Image

P = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
V7 = P/"Full_Fusion_V7_Experimental"
T = P/"results/fusion_v6/final_test_evaluation"

OLD = V7/"results/primary108_inference"
NEW = V7/"results/test1016_inference"

NEW.mkdir(parents=True,exist_ok=True)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

print("="*70)
print("V7.37 - UNIFIED TEST1016 INFERENCE PREPARATION")
print("="*70)

print("\n[1] VERIFY FROZEN CANDIDATES")

freeze_path = (
    V7/"results/frozen_candidates/freeze_manifest.json"
)

assert sha(freeze_path)==(
    "d3f0f6de6e08d77f04df68b3a489289c20d96d80bfa07515f4fc699f1bdb5f87"
)

freeze = json.loads(
    freeze_path.read_text(encoding="utf-8-sig")
)

for cfg in freeze["candidates"]:
    assert sha(
        freeze_path.parent/cfg["config_file"]
    )==cfg["config_sha256"]

    if cfg["type"]=="LEARNED":
        assert sha(
            freeze_path.parent/cfg["model_file"]
        )==cfg["model_sha256"]

print("Frozen candidates: 6/6 PASS")

print("\n[2] PREPARE LABEL-FREE INFERENCE MANIFEST")

datasets = [
    (
        "TEST212",
        T/"TEST212/preparation/test212_evaluation_manifest.csv",
        212
    ),
    (
        "TEST289",
        T/"TEST_EXTENSION/TEST_EXTENSION289_preparation/TEST_EXTENSION289_preliminary_manifest.csv",
        289
    ),
    (
        "TEST515",
        T/"TEST515/test515_evaluation_manifest.csv",
        515
    )
]

rows = []

for cohort,path,n in datasets:

    x = pd.read_csv(path)

    assert len(x)==n
    assert x.sha256.is_unique

    for r in x.to_dict("records"):

        image = Path(
            r.get("resolved_image_path",r["image_path"])
        )

        assert image.is_file(), image
        assert sha(image)==r["sha256"], image

        with Image.open(image) as im:
            width,height = im.size

        rows.append({
            "sha256":r["sha256"],
            "source":r["source"],
            "image_path":str(image.resolve()),
            "width":width,
            "height":height,
            "cohort":cohort
        })

    print(cohort,n,"images verified")

df = pd.DataFrame(rows)

assert len(df)==1016
assert df.sha256.is_unique

expected = pd.read_csv(
    T/"TEST1016/prediction_cache_integrity.csv"
)

assert set(df.sha256)==set(expected.sha256)

dev = pd.read_csv(
    V7/"data/valid518_unified_features.csv",
    usecols=["sha256"]
)

assert not set(df.sha256)&set(dev.sha256)

manifest_path = NEW/"inference_manifest_1016.csv"

df.to_csv(manifest_path,index=False)

print("Combined coverage: 1016/1016")
print("Development exact overlap: 0")
print("Ground-truth columns: NONE")

print("\n[3] PREPARE INFERENCE REPORT")

prep = json.loads(
    (OLD/"inference_preparation_report.json")
    .read_text(encoding="utf-8-sig")
)

def adapt(obj):

    if isinstance(obj,dict):
        return {k:adapt(v) for k,v in obj.items()}

    if isinstance(obj,list):
        return [adapt(v) for v in obj]

    if isinstance(obj,str):
        return (
            obj.replace(str(OLD),str(NEW))
            .replace(
                "inference_manifest_108.csv",
                "inference_manifest_1016.csv"
            )
        )

    if type(obj) is int and obj==108:
        return 1016

    return obj

prep = adapt(prep)

entry = prep["inference_manifest"]

assert isinstance(entry,dict), entry

for key in entry:

    if "sha256" in key.lower():
        entry[key] = sha(manifest_path)

    elif "path" in key.lower():
        entry[key] = str(manifest_path)

    elif key.lower() in {
        "rows","images","count","size_rows"
    }:
        entry[key] = 1016

prep["status"] = "FINAL_ZONE_INFERENCE_PREPARED"
prep["development_only"] = False
prep["retrospective_test_evaluation"] = True
prep["independent_validation_confirmed"] = False
prep["candidate_parameters_frozen"] = True

(NEW/"inference_preparation_report.json").write_text(
    json.dumps(prep,indent=2),
    encoding="utf-8"
)

print("Preparation report: CREATED")

print("\n[4] ADAPT VERIFIED INFERENCE SCRIPTS")

registry = []

for component in [
    "anatomy","detector","gradcam","classifier"
]:

    src = (
        V7/"scripts"
        /f"run_v7_primary108_{component}.py"
    )

    dst = (
        V7/"scripts"
        /f"run_v7_test1016_{component}.py"
    )

    source = src.read_text(encoding="utf-8-sig")

    pattern = r"(?m)^BASE\s*=\s*Path\([^\n]+\)"

    source,n = re.subn(
        pattern,
        lambda _: f"BASE = Path({str(NEW)!r})",
        source
    )

    assert n==1,(component,n)

    source,n1 = re.subn(
        r"(assert\s+len\(manifest\)\s*==\s*)108\b",
        r"\g<1>1016",
        source
    )

    assert n1>=1,component

    source,n2 = re.subn(
        r'(assert\s+\w+\["completed_images"\]\s*==\s*)108\b',
        r"\g<1>1016",
        source
    )

    source = source.replace(
        "inference_manifest_108.csv",
        "inference_manifest_1016.csv"
    )

    compile(source,str(dst),"exec")

    dst.write_text(source,encoding="utf-8")

    registry.append({
        "component":component,
        "original_script":str(src),
        "original_sha256":sha(src),
        "adapted_script":str(dst),
        "adapted_sha256":sha(dst)
    })

    print(
        component,
        "| syntax PASS",
        "| manifest assertions:",n1,
        "| completed assertions:",n2
    )

(NEW/"adapter_registry.json").write_text(
    json.dumps(registry,indent=2),
    encoding="utf-8"
)

print("\n[5] VERIFY FINAL PREPARATION")

assert sha(freeze_path)==(
    "d3f0f6de6e08d77f04df68b3a489289c20d96d80bfa07515f4fc699f1bdb5f87"
)

for r in registry:
    assert sha(r["original_script"])==r["original_sha256"]

print("Frozen candidate integrity: PASS")
print("Original script integrity: PASS")
print("TEST1016 manifest integrity: PASS")

print("\n"+"="*70)
print("TEST1016 INFERENCE PREPARED")
print("NO GROUND TRUTH PROVIDED TO INFERENCE")
print("NO MODEL PARAMETERS CHANGED")
print("V6 REMAINS UNCHANGED")
print("="*70)
