import ast
import gc
import json
import hashlib
import time

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from PIL import Image, ImageOps

from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter
)

from classifier_mix_models import (
    load_model,
    prepare_model_image
)

from gradcam_mix_core import HeterogeneousCAM

from gradcam_mix_metrics import (
    extract_peaks,
    point_inside_boxes
)

EXP = Path(__file__).resolve().parent

FINAL = (
    EXP / "results/gradcam_mix_v1"
    / "final_component"
)

CONFIG_PATH = FINAL / "gradcam_mix_config.json"

SHAPE = (256, 256)
EPS = 1e-12


# ==================================================
# General utilities.
# ==================================================

def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def read_image(image):

    if isinstance(image, (str, Path)):

        with Image.open(image) as source:

            return source.convert("RGB")

    if isinstance(image, Image.Image):

        return image.convert("RGB")

    if isinstance(image, np.ndarray):

        assert image.dtype == np.uint8

        return Image.fromarray(
            image
        ).convert("RGB")

    raise TypeError(
        f"Unsupported image type: {type(image)}"
    )


def synchronize(device):

    if str(device).startswith("cuda"):

        torch.cuda.synchronize(device)


# ==================================================
# Reuse verified research algorithms.
# ==================================================

def extract_functions(path, names, namespace):

    tree = ast.parse(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )

    nodes = []

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):

            if node.name in names:

                nodes.append(node)

        elif isinstance(node, ast.Assign):

            targets = {

                target.id

                for target in node.targets

                if isinstance(target, ast.Name)
            }

            if targets & names:

                nodes.append(node)

    module = ast.Module(

        body=nodes,

        type_ignores=[]
    )

    exec(

        compile(module, str(path), "exec"),

        namespace
    )

    assert names <= set(namespace)


def load_algorithms():

    namespace = dict(globals())

    dependencies = [

        (

            "run_gradcam_multilayer_mix.py",

            {

                "METHODS",

                "LAYERS",

                "WEIGHTS",

                "METHOD_PAIRS",

                "normalize",

                "weighted_mix",

                "geometric_mix",

                "create_combinations"
            }
        ),

        (

            "run_gradcam_heterogeneous_mix.py",

            {

                "quality_weights",

                "weighted_average",

                "mix_algorithms"
            }
        ),

        (

            "run_gradcam_classifier_b_and_candidate_pool.py",

            {

                "candidate_pool",

                "rank_pool",

                "suppress_candidates"
            }
        ),

        (

            "run_gradcam_anatomy_mix.py",

            {

                "apply_anatomy"
            }
        ),

        (

            "run_gradcam_heterogeneous_nested_cv.py",

            {

                "rerank_pool"
            }
        )
    ]

    for filename, names in dependencies:

        extract_functions(

            EXP / filename,

            names,

            namespace
        )

    return namespace


# ==================================================
# Anatomy features.
#
# Same geometry as Stage 11.8A.
# ==================================================

def resize_mask(mask):

    image = Image.fromarray(

        mask.astype(np.uint8) * 255
    )

    image = image.resize(

        (256, 256),

        resample=Image.Resampling.NEAREST
    )

    return np.asarray(image) > 0


def normalize_positive(array):

    array = np.maximum(

        np.asarray(array, dtype=np.float32),

        0
    )

    lo = float(array.min())

    hi = float(array.max())

    if hi - lo <= EPS:

        return np.zeros_like(array)

    return (array - lo) / (hi - lo)


def build_anatomy_features(
    anatomy_result,
    width,
    height
):

    if anatomy_result is None:

        original_zones = np.zeros(

            (3, height, width),

            dtype=bool
        )

        original_union = np.zeros(

            (height, width),

            dtype=bool
        )

    else:

        original_zones = np.asarray(

            anatomy_result["masks"],

            dtype=bool
        )

        original_union = np.asarray(

            anatomy_result["union_mask"],

            dtype=bool
        )

    assert original_zones.shape == (

        3, height, width
    )

    assert original_union.shape == (

        height, width
    )

    assert np.array_equal(

        original_zones.any(axis=0),

        original_union
    )

    zones = np.stack([

        resize_mask(mask)

        for mask in original_zones
    ])

    union = resize_mask(original_union)

    assert np.array_equal(

        zones.any(axis=0),

        union
    )

    available = bool(union.any())

    diagonal = np.hypot(width, height)

    sampling = (

        height / 256 / diagonal,

        width / 256 / diagonal
    )

    if available:

        distance_inside = distance_transform_edt(

            np.pad(

                union,

                1,

                constant_values=False
            ),

            sampling=sampling

        )[1:-1, 1:-1]

        distance_outside = distance_transform_edt(

            ~union,

            sampling=sampling
        )

        inside_normalized = normalize_positive(

            distance_inside
        )

        soft = gaussian_filter(

            union.astype(np.float32),

            sigma=3.0
        )

        zone_distance = []

        for zone in zones:

            if zone.any():

                distance = distance_transform_edt(

                    np.pad(

                        zone,

                        1,

                        constant_values=False
                    ),

                    sampling=sampling

                )[1:-1, 1:-1]

                zone_distance.append(

                    normalize_positive(distance)
                )

            else:

                zone_distance.append(

                    np.zeros(

                        SHAPE,

                        dtype=np.float32
                    )
                )

        zone_distance = np.stack(zone_distance)

    else:

        distance_inside = np.zeros(SHAPE)

        distance_outside = np.zeros(SHAPE)

        inside_normalized = np.zeros(SHAPE)

        soft = np.zeros(SHAPE)

        zone_distance = np.zeros((3, *SHAPE))

    return {

        "union_mask": union,

        "zone_masks": zones,

        "distance_inside":

            distance_inside.astype(np.float32),

        "distance_outside":

            distance_outside.astype(np.float32),

        "distance_inside_normalized":

            inside_normalized.astype(np.float32),

        "soft_anatomy":

            soft.astype(np.float32),

        "zone_distance_normalized":

            zone_distance.astype(np.float32),

        "anatomy_available": available,

        "original_union": original_union
    }


# ==================================================
# Grad-CAM MIX runtime component.
# ==================================================

class GradCAMMIX:

    def __init__(
        self,
        device="cuda:0",
        verify_hashes=True,
        config_path=CONFIG_PATH
    ):

        self.device = torch.device(device)

        self.config_path = Path(config_path)

        self.config = read_json(
            self.config_path
        )

        self.methods = self.config["methods"]

        self.registry = self.config["models"]

        self.verify_hashes = verify_hashes

        self.models = {}

        self.analyzers = {}

        self.legacy_analyzers = {}

        self.anatomy_component = None

        if verify_hashes:

            self.verify_dependencies()

        self.alg = load_algorithms()

    def verify_dependencies(self):

        for key in [

            "validation_lock",

            "core_implementation",

            "metrics_implementation",

            "candidate_registry",

            "model_inventory"
        ]:

            entry = self.config[key]

            assert sha256_file(

                entry["path"]

            ) == entry["sha256"], key

        for name, entry in (

            self.config["dependencies"].items()
        ):

            assert sha256_file(

                entry["path"]

            ) == entry["sha256"], name

            assert read_json(

                entry["path"]

            )["status"] == "FROZEN"

        for name, entry in (

            self.config["historical_implementations"].items()
        ):

            assert sha256_file(

                entry["path"]

            ) == entry["sha256"], name

        for model_id, entry in (

            self.registry.items()
        ):

            assert sha256_file(

                entry["weights"]

            ) == entry["checkpoint_sha256"], model_id

        for name, entry in self.config.get(
            "runtime_source_dependencies", {}
        ).items():

            assert sha256_file(
                entry["path"]
            ) == entry["sha256"], name

        if self.config.get("status") == "FROZEN":

            assert (
                self.config_path.parent / "_FROZEN.json"
            ).is_file()

        lock_path = self.config_path.parent / "_FROZEN.json"

        if lock_path.exists():

            lock = read_json(lock_path)

            assert lock["status"] == "FROZEN"

            assert sha256_file(

                self.config_path

            ) == lock["config_sha256"]

            assert sha256_file(

                Path(__file__)

            ) == lock["runtime_sha256"]

    def load_base_model(self, model_id):

        if model_id in self.models:

            return self.models[model_id]

        entry = self.registry[model_id]

        model, state_hash = load_model(

            architecture=entry["architecture"],

            weights_path=entry["weights"],

            device=str(self.device),

            state_dict_key=entry["state_dict_key"],

            expected_sha256=(

                entry["checkpoint_sha256"]

                if self.verify_hashes else None
            )
        )

        model.eval()

        self.models[model_id] = model

        return model

    def load_analyzer(self, model_id):

        if model_id in self.analyzers:

            return self.analyzers[model_id]

        entry = self.registry[model_id]

        model = self.load_base_model(model_id)

        analyzer = HeterogeneousCAM(

            model=model,

            architecture=entry["architecture"],

            model_id=model_id,

            image_size=entry["image_size"],

            device=str(self.device)
        )

        self.analyzers[model_id] = analyzer

        return analyzer

    def predict_individual(
        self,
        image,
        model_ids
    ):

        image = read_image(image)

        results = {}

        for model_id in dict.fromkeys(model_ids):

            analyzer = self.load_analyzer(model_id)

            result = analyzer.predict(

                image,

                output_size=SHAPE
            )

            assert len(result["maps"]) == 15

            for cam in result["maps"].values():

                assert cam.shape == SHAPE

                assert np.isfinite(cam).all()

            results[model_id] = result

        return results

    # ==============================================
    # Single and paired model CAM reconstruction.
    # ==============================================

    def resolve_single(
        self,
        model_id,
        configuration,
        individual,
        cache
    ):

        key = (model_id, configuration)

        if key in cache:

            return cache[key]

        maps = individual[model_id]["maps"]

        if configuration in maps:

            result = maps[configuration]

        else:

            combinations = {

                name: cam

                for name, family, cam in

                self.alg["create_combinations"](maps)
            }

            result = combinations[configuration]

        cache[key] = result

        return result

    def resolve_member(
        self,
        member,
        individual,
        cache
    ):

        model = member["candidate_model"]

        configuration = member["configuration"]

        if member["candidate_type"] == "SINGLE_MODEL":

            return self.resolve_single(

                model,

                configuration,

                individual,

                cache
            )

        assert member["candidate_type"] == "MODEL_PAIR"

        first, second = model.split("__")

        base_configuration, algorithm = (

            configuration.rsplit("__", 1)
        )

        a = self.resolve_single(

            first,

            base_configuration,

            individual,

            cache
        )

        b = self.resolve_single(

            second,

            base_configuration,

            individual,

            cache
        )

        normalize = self.alg["normalize"]

        if algorithm.startswith("V4_WEIGHT_"):

            weight = float(

                algorithm.rsplit("_", 1)[1]
            )

            return normalize(

                weight*a + (1-weight)*b
            )

        if algorithm == "MAXIMUM":

            return normalize(np.maximum(a, b))

        if algorithm == "GEOMETRIC":

            return normalize(

                np.sqrt(

                    a.astype(np.float64)

                    * b.astype(np.float64)
                )
            )

        raise ValueError(configuration)

    # ==============================================
    # Historical CAM maps.
    #
    # Original padded-coordinate implementation.
    # ==============================================

    def legacy_predict(self, image, model_id):

        import run_v4_v5_gradcam_improved as improved

        entry = self.registry[model_id]

        model = self.load_base_model(model_id)

        if model_id not in self.legacy_analyzers:

            self.legacy_analyzers[model_id] = (

                improved.CAMMethods(model)
            )

        analyzer = self.legacy_analyzers[model_id]

        tensor = prepare_model_image(

            image,

            model_id,

            entry["image_size"]

        ).unsqueeze(0).to(self.device)

        maps, probability = analyzer.calculate(

            tensor,

            entry["image_size"]
        )

        return {

            "maps": maps,

            "probability": probability,

            "image_size": entry["image_size"]
        }

    def legacy_fuse(
        self,
        legacy,
        method,
        anatomy,
        width,
        height
    ):

        import run_v4_v5_gradcam_anatomy_fusion as af

        namespace = {

            "np": np,

            "cv2": cv2,

            "af": af
        }

        extract_functions(

            EXP / "run_gradcam_distance_mix_v1.py",

            {

                "normalize",

                "distance_map",

                "make_variants",

                "LAYER_WEIGHTS",

                "DISTANCE_WEIGHTS"
            },

            namespace
        )

        size = legacy["image_size"]

        raw_mask = Image.fromarray(

            anatomy["original_union"].astype(np.uint8)

            * 255
        )

        padded = ImageOps.pad(

            raw_mask,

            (size, size),

            method=Image.Resampling.NEAREST,

            color=0,

            centering=(0.5, 0.5)
        )

        padded = np.asarray(padded) > 0

        variants = namespace["make_variants"](

            legacy["maps"],

            padded
        )

        cam = variants[

            method["legacy_configuration"]
        ]

        marker = Image.new(

            "L", (width, height), 255
        )

        marker = ImageOps.pad(

            marker,

            (size, size),

            method=Image.Resampling.LANCZOS,

            color=0,

            centering=(0.5, 0.5)
        )

        x1, y1, x2, y2 = marker.getbbox()

        result = cv2.resize(

            cam[y1:y2, x1:x2].astype(np.float32),

            (256, 256),

            interpolation=cv2.INTER_LINEAR
        )

        return np.maximum(result, 0)

    # ==============================================
    # Cached CAM fusion.
    # ==============================================

    def fuse_cached(
        self,
        individual,
        anatomy,
        method_name,
        image_shape,
        legacy=None,
        candidate_cache=None
    ):

        method = self.methods[method_name]

        family = method["family"]

        height, width = image_shape

        cache = (

            {}

            if candidate_cache is None

            else candidate_cache
        )

        start = time.perf_counter()

        raw_heatmap = None

        heatmap = None

        points = []

        raw_points = []

        if family == "MODERN_MAP":

            raw_heatmap = self.resolve_single(

                method["model_id"],

                method["cam_configuration"],

                individual,

                cache
            )

            heatmap = dict(

                self.alg["apply_anatomy"](

                    raw_heatmap,

                    anatomy
                )

            )[method["anatomy_method"]]

        elif family == "LEGACY_MAP":

            assert legacy is not None

            heatmap = self.legacy_fuse(

                legacy[method["model_id"]],

                method,

                anatomy,

                width,

                height
            )

        elif family in [

            "HETEROGENEOUS_MAP",

            "EXACT_CLASSIFIER_B_MAP",

            "CANDIDATE_POOL"
        ]:

            members = method["members"]

            rows = [

                SimpleNamespace(**member)

                for member in members
            ]

            maps = [

                self.resolve_member(

                    member,

                    individual,

                    cache
                )

                for member in members
            ]

            if family == "CANDIDATE_POOL":

                candidates = self.alg["candidate_pool"](

                    maps,

                    rows,

                    method["peaks_per_map"]
                )

                ranked = self.alg["rank_pool"](

                    candidates,

                    maps,

                    method["ranker"]
                )

                raw_points = self.alg[

                    "suppress_candidates"

                ](

                    ranked,

                    method["suppression_radius"]

                )[:method["maximum_candidates"]]

                points = self.alg["rerank_pool"](

                    raw_points,

                    anatomy,

                    method["anatomy_method"]
                )

            else:

                stack = np.stack(maps)

                combinations = dict(

                    self.alg["mix_algorithms"](

                        stack,

                        rows
                    )
                )

                raw_heatmap = combinations[

                    method["mix_algorithm"]
                ]

                heatmap = dict(

                    self.alg["apply_anatomy"](

                        raw_heatmap,

                        anatomy
                    )

                )[method["anatomy_method"]]

        else:

            raise ValueError(family)

        if heatmap is not None:

            assert heatmap.shape == SHAPE

            assert np.isfinite(heatmap).all()

            points = extract_peaks(

                heatmap,

                k=5,

                minimum_distance=0.05
            )

        result = {

            "method": method_name,

            "family": family,

            "output_type": method["output_type"],

            "coordinate_frame":

                "ORIGINAL_IMAGE_NORMALIZED",

            "image_shape": [height, width],

            "heatmap": heatmap,

            "raw_heatmap": raw_heatmap,

            "points": points,

            "raw_points": raw_points,

            "candidate_count": len(points),

            "anatomy_available":

                bool(anatomy["union_mask"].any()),

            "required_models":

                method["required_models"],

            "fusion_ms":

                (time.perf_counter()-start)*1000
        }

        return result

    # ==============================================
    # Full prediction.
    # ==============================================

    def predict_all_methods(
        self,
        image,
        methods=None,
        anatomy_result=None,
        use_anatomy=True,
        return_individual=False
    ):

        synchronize(self.device)

        total_start = time.perf_counter()

        image = read_image(image)

        width, height = image.size

        methods = list(

            self.methods

            if methods is None

            else methods
        )

        assert methods

        assert len(methods) == len(set(methods))

        assert set(methods) <= set(self.methods)

        anatomy_start = time.perf_counter()

        anatomy_computed = False

        if use_anatomy and anatomy_result is None:

            from anatomy_mix_final import AnatomyMIX

            if self.anatomy_component is None:

                self.anatomy_component = AnatomyMIX(

                    device=self.device.index or 0,

                    verify_hashes=self.verify_hashes
                )

            anatomy_result = (

                self.anatomy_component.predict(image)
            )

            anatomy_computed = True

        if not use_anatomy:

            anatomy_result = None

        anatomy = build_anatomy_features(

            anatomy_result,

            width,

            height
        )

        synchronize(self.device)

        anatomy_ms = (

            time.perf_counter()-anatomy_start

        )*1000

        modern_models = set()

        legacy_models = set()

        for name in methods:

            recipe = self.methods[name]

            if recipe["family"] == "LEGACY_MAP":

                legacy_models.update(

                    recipe["required_models"]
                )

            else:

                modern_models.update(

                    recipe["required_models"]
                )

        inference_start = time.perf_counter()

        individual = self.predict_individual(

            image,

            sorted(modern_models)
        )

        legacy = {

            model_id:

                self.legacy_predict(

                    image,

                    model_id
                )

            for model_id in sorted(legacy_models)
        }

        synchronize(self.device)

        inference_ms = (

            time.perf_counter()-inference_start

        )*1000

        cache = {}

        results = {}

        for name in methods:

            results[name] = self.fuse_cached(

                individual=individual,

                anatomy=anatomy,

                method_name=name,

                image_shape=(height, width),

                legacy=legacy,

                candidate_cache=cache
            )

        synchronize(self.device)

        output = {

            "methods": results,

            "image_shape": [height, width],

            "anatomy_available":

                bool(anatomy["union_mask"].any()),

            "anatomy_computed": anatomy_computed,

            "modern_model_inferences":

                len(modern_models),

            "legacy_model_inferences":

                len(legacy_models),

            "unique_base_models":

                len(modern_models | legacy_models),

            "timing": {

                "anatomy_ms": anatomy_ms,

                "cam_inference_ms": inference_ms,

                "fusion_ms": sum(

                    r["fusion_ms"]

                    for r in results.values()
                ),

                "total_ms":

                    (time.perf_counter()-total_start)*1000
            }
        }

        if return_individual:

            output["individual"] = individual

            output["legacy"] = legacy

            output["anatomy_features"] = anatomy

        return output

    def predict(
        self,
        image,
        method=None,
        anatomy_result=None,
        use_anatomy=True,
        return_individual=False
    ):

        if method is None:

            method = self.config[

                "default_heatmap_method"
            ]

        output = self.predict_all_methods(

            image,

            methods=[method],

            anatomy_result=anatomy_result,

            use_anatomy=use_anatomy,

            return_individual=return_individual
        )

        result = dict(output["methods"][method])

        result["timing"] = output["timing"]

        if return_individual:

            result["individual"] = output["individual"]

        return result

    # ==============================================
    # Fusion-ready candidate pool.
    # ==============================================

    def build_candidate_pool(
        self,
        prediction,
        methods=None,
        per_method_k=5,
        suppression_radius=0.025
    ):

        outputs = prediction.get("methods")

        if outputs is None:

            outputs = {

                prediction["method"]: prediction
            }

        if methods is None:

            methods = list(outputs)

        candidates = []

        for method in methods:

            for rank, point in enumerate(

                outputs[method]["points"][:per_method_k],

                1
            ):

                candidates.append({

                    "source_method": method,

                    "rank": rank,

                    "x": float(point["x"]),

                    "y": float(point["y"]),

                    "source_score": float(

                        point.get(

                            "ranking_score",

                            point.get("score", 0)
                        )
                    )
                })

        # Round-robin order preserves representation
        # of every selected CAM method.
        #
        # Scores from different methods are not
        # treated as calibrated probabilities.

        candidates.sort(

            key=lambda p: (

                p["rank"],

                methods.index(p["source_method"])
            )
        )

        selected = []

        for candidate in candidates:

            matched = None

            for previous in selected:

                distance = np.hypot(

                    candidate["x"]-previous["x"],

                    candidate["y"]-previous["y"]
                )

                if distance < suppression_radius:

                    matched = previous

                    break

            support = {

                "method":

                    candidate["source_method"],

                "rank": candidate["rank"],

                "source_score":

                    candidate["source_score"]
            }

            if matched is None:

                selected.append({

                    **candidate,

                    "support": [support]
                })

            else:

                matched["support"].append(support)

        for candidate in selected:

            candidate["support_count"] = len({

                item["method"]

                for item in candidate["support"]
            })

        return selected

    def close(self):

        for analyzer in self.analyzers.values():

            analyzer.close()

        for analyzer in self.legacy_analyzers.values():

            analyzer.close()

        self.analyzers.clear()

        self.legacy_analyzers.clear()

        self.models.clear()

        if self.anatomy_component is not None:

            if hasattr(self.anatomy_component, "close"):

                self.anatomy_component.close()

            self.anatomy_component = None

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()


if __name__ == "__main__":

    component = GradCAMMIX(

        device="cuda:0",

        verify_hashes=True
    )

    try:

        print("=" * 90)

        print("GRAD-CAM MIX FINAL COMPONENT")

        print("=" * 90)

        print("Configuration: PASS")

        print("Dependencies: PASS")

        print("Checkpoint hashes: PASS")

        print("Methods:", list(component.methods))

        print("Registered models:", len(component.registry))

        print("Default heatmap:",

              component.config["default_heatmap_method"])

        print("Default pool:",

              component.config["default_candidate_pool_method"])

        print("Runtime import: PASS")

        print("STATUS: PREPARED_NOT_FROZEN")

    finally:

        component.close()

