import json
import hashlib
from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache

APP = Path(__file__).resolve().parents[1]
FUSION = APP / "ai-service/fusion_v6"
DEPLOYMENT = FUSION / "deployment"
TOOLS = APP / "deployment_tools"

FINAL = FUSION / "results/classifier_mix_v1/final_component"

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

@lru_cache(maxsize=None)
def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

config = read_json(
    FINAL / "classifier_mix_config.json"
)

lock = read_json(
    FINAL / "_FROZEN.json"
)

mapping = read_json(
    DEPLOYMENT / "runtime_path_mapping.json"
)

index = defaultdict(set)

for entry in mapping.values():

    path = (
        FUSION / entry["relative_path"]
    ).resolve()

    assert path.is_relative_to(FUSION.resolve())
    assert path.is_file()

    index[entry["sha256"]].add(path)

requirements = []

def check(group, name, path, expected):

    target = path.resolve()

    row = {
        "group": group,
        "name": name,
        "target": str(target),
        "sha256": expected,
        "local_source": None
    }

    if not target.is_relative_to(FUSION.resolve()):

        row["status"] = "EXTERNAL_TARGET"

    elif target.is_file():

        actual = sha256(str(target))

        row["status"] = (
            "ALREADY_VALID"
            if actual == expected
            else "HASH_MISMATCH"
        )

    else:

        candidates = sorted(
            index.get(expected, [])
        )

        candidates = [
            p for p in candidates
            if sha256(str(p)) == expected
        ]

        if candidates:

            row["local_source"] = str(candidates[0])
            row["status"] = "LOCAL_LINK_POSSIBLE"

        else:

            row["status"] = "LOCAL_SOURCE_MISSING"

    requirements.append(row)

check(
    "CONFIG",
    "classifier_mix_config.json",
    FINAL / "classifier_mix_config.json",
    lock["config_sha256"]
)

for filename, expected in lock["artifact_sha256"].items():

    check(
        "ARTIFACT",
        filename,
        FINAL / filename,
        expected
    )

for filename, expected in lock["source_sha256"].items():

    check(
        "SOURCE_CODE",
        filename,
        FUSION / filename,
        expected
    )

registry = config["model_registry"]

assert isinstance(registry, dict)

for name, row in registry.items():

    check(
        "MODEL_WEIGHT",
        name,
        FUSION / row["relative_weights"],
        row["checkpoint_sha256"]
    )

counts = Counter(
    row["status"] for row in requirements
)

groups = Counter(
    row["group"] for row in requirements
)

output = TOOLS / "classifier_local_layout_plan.json"

output.write_text(
    json.dumps(
        requirements,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("=" * 65)
print("11.93.5.2.3 - CLASSIFIER LOCAL LAYOUT PLAN")
print("=" * 65)

print("Frozen status:", lock["status"])
print("Required files:", len(requirements))

print("\n[1] REQUIREMENT GROUPS")

for group, count in sorted(groups.items()):
    print(group, ":", count)

print("\n[2] RESOLUTION STATUS")

for status, count in sorted(counts.items()):
    print(status, ":", count)

print("\n[3] MODEL WEIGHTS")

for row in requirements:

    if row["group"] == "MODEL_WEIGHT":

        print(
            row["name"],
            "|", row["status"]
        )

print("\n[4] PROBLEMS")

problems = [
    row for row in requirements
    if row["status"] not in (
        "ALREADY_VALID",
        "LOCAL_LINK_POSSIBLE"
    )
]

for row in problems[:10]:

    print(
        row["group"],
        "|", row["name"],
        "|", row["status"]
    )

print("Total problems:", len(problems))

print("\n" + "=" * 65)
print("Report:", output.name)
print("Links created: 0")
print("Additional weight copies: 0")
print("Classifier source code: UNCHANGED")
print("Frozen files: UNCHANGED")
print("Original research: UNCHANGED")
print("STATUS:", "PLAN READY" if not problems else "REVIEW REQUIRED")
print("=" * 65)
