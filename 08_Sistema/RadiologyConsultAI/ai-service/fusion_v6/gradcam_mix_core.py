import gc
import time

import numpy as np

from PIL import Image, ImageOps

import torch
import torch.nn.functional as F

from classifier_mix_models import (
    load_model,
    prepare_model_image
)

CAM_METHODS = [

    "GRADCAM",
    "GRADCAM_PLUS_PLUS",
    "LAYERCAM",
    "HIRESCAM",
    "EIGENCAM"
]

LAYER_REGISTRY = {

    "DenseNet161": {

        "L1": "features.denseblock2",

        "L2": "features.denseblock3",

        "L3": "features.denseblock4"
    },

    "ConvNeXt-Tiny": {

        "L1": "features.3",

        "L2": "features.5",

        "L3": "features.7"
    },

    "EfficientNetV2-S": {

        "L1": "features.4",

        "L2": "features.6",

        "L3": "features.7"
    },

    "ResNet50": {

        "L1": "layer2",

        "L2": "layer3",

        "L3": "layer4"
    },

    "Swin-Tiny": {

        "L1": "features.3",

        "L2": "features.5",

        "L3": "features.7"
    }
}

EPS = 1e-12


def synchronize(device):

    if str(device).startswith("cuda"):

        torch.cuda.synchronize(device)


def normalize_map(cam):

    cam = np.asarray(
        cam,
        dtype=np.float32
    )

    assert cam.ndim == 2

    assert np.isfinite(cam).all()

    cam = np.maximum(cam, 0)

    minimum = float(cam.min())

    maximum = float(cam.max())

    if maximum - minimum <= EPS:

        return np.zeros_like(
            cam,
            dtype=np.float32
        )

    return (

        (cam - minimum)

        / (maximum - minimum)

    ).astype(np.float32)


def resolve_module(model, path):

    modules = dict(
        model.named_modules()
    )

    if path not in modules:

        raise KeyError(

            f"Layer not found: {path}"
        )

    return modules[path]


def to_nchw(tensor, architecture):

    assert tensor.ndim == 4

    if architecture == "Swin-Tiny":

        return tensor.permute(
            0, 3, 1, 2
        ).contiguous()

    return tensor


def resize_cam(cam, height, width):

    tensor = torch.from_numpy(

        np.ascontiguousarray(
            cam,
            dtype=np.float32
        )

    )[None, None]

    result = F.interpolate(

        tensor,

        size=(height, width),

        mode="bilinear",

        align_corners=False
    )

    return result[0, 0].numpy()


def preprocessing_geometry(
    image,
    model_id,
    image_size
):

    width, height = image.size

    if model_id in {

        "IND_DenseNet_V2A",

        "IND_DenseNet_V2B"
    }:

        return {

            "mode": "DIRECT_RESIZE",

            "original_width": width,

            "original_height": height,

            "input_size": image_size,

            "content_width": image_size,

            "content_height": image_size,

            "left": 0,

            "top": 0
        }

    # Recover the exact content geometry used by
    # PIL ImageOps.pad, including integer rounding.
    marker = Image.new(

        "L",

        (width, height),

        color=255
    )

    padded = ImageOps.pad(

        marker,

        (image_size, image_size),

        method=Image.Resampling.LANCZOS,

        color=0,

        centering=(0.5, 0.5)
    )

    bbox = padded.getbbox()

    assert bbox is not None

    left, top, right, bottom = bbox

    return {

        "mode": "RESIZE_WITH_PADDING",

        "original_width": width,

        "original_height": height,

        "input_size": image_size,

        "content_width": right - left,

        "content_height": bottom - top,

        "left": left,

        "top": top
    }


def restore_original_coordinates(
    native_cam,
    geometry,
    output_size=None
):

    size = geometry["input_size"]

    # First map to the classifier input canvas.
    canvas = resize_cam(

        native_cam,

        size,

        size
    )

    left = geometry["left"]

    top = geometry["top"]

    right = left + geometry[
        "content_width"
    ]

    bottom = top + geometry[
        "content_height"
    ]

    # Remove artificial black padding.
    content = canvas[

        top:bottom,

        left:right
    ]

    assert content.size > 0

    if output_size is None:

        height = geometry[
            "original_height"
        ]

        width = geometry[
            "original_width"
        ]

    else:

        height, width = output_size

    restored = resize_cam(

        content,

        height,

        width
    )

    return normalize_map(restored)


def compute_eigencam_original(activation):

    # activation: C x H x W
    c, h, w = activation.shape

    matrix = activation.reshape(

        c, h * w

    ).T.astype(np.float64)

    matrix -= matrix.mean(

        axis=0,

        keepdims=True
    )

    if np.max(np.abs(matrix)) <= EPS:

        return np.zeros(
            (h, w),
            dtype=np.float32
        )

    # Principal spatial component via the
    # smaller Gram matrix.
    gram = matrix @ matrix.T

    values, vectors = np.linalg.eigh(
        gram
    )

    index = int(np.argmax(values))

    projection = vectors[:, index] * np.sqrt(

        max(float(values[index]), 0.0)
    )

    # Fix the arbitrary PCA sign without GT labels.
    if abs(projection.min()) > abs(projection.max()):

        projection = -projection

    cam = projection.reshape(h, w)

    return normalize_map(cam)




# ==================================================
# Validated iterative EigenCAM implementation.
# ==================================================

from scipy.linalg import eigh

from scipy.sparse.linalg import (
    eigsh,
    LinearOperator,
    ArpackNoConvergence,
    ArpackError
)

SEED = 20261216

def centered_matrix(activation):

    c, h, w = activation.shape

    matrix = activation.reshape(
        c, h * w
    ).T.astype(np.float64)

    matrix -= matrix.mean(
        axis=0,
        keepdims=True
    )

    return matrix, h, w

def projection_to_map(
    value,
    vector,
    h,
    w
):

    projection = vector * np.sqrt(
        max(float(value), 0.0)
    )

    if abs(projection.min()) > abs(projection.max()):

        projection = -projection

    return normalize_map(
        projection.reshape(h, w)
    )

def eigencam_subset(activation):

    matrix, h, w = centered_matrix(
        activation
    )

    if np.max(np.abs(matrix)) <= EPS:

        return np.zeros(
            (h, w),
            dtype=np.float32
        )

    gram = matrix @ matrix.T

    n = gram.shape[0]

    values, vectors = eigh(

        gram,

        subset_by_index=[n - 1, n - 1],

        driver="evr",

        check_finite=False
    )

    return projection_to_map(

        values[-1],

        vectors[:, -1],

        h, w
    )

def eigencam_iterative(activation):

    matrix, h, w = centered_matrix(
        activation
    )

    if np.max(np.abs(matrix)) <= EPS:

        return np.zeros(
            (h, w),
            dtype=np.float32
        )

    n = matrix.shape[0]

    if n < 3:

        return eigencam_subset(
            activation
        )

    # Matrix-free multiplication:
    # (A @ A.T) @ x = A @ (A.T @ x)

    operator = LinearOperator(

        shape=(n, n),

        matvec=lambda x: (
            matrix @ (matrix.T @ x)
        ),

        dtype=np.float64
    )

    rng = np.random.default_rng(SEED)

    v0 = rng.standard_normal(n)

    values, vectors = eigsh(

        operator,

        k=1,

        which="LA",

        v0=v0,

        tol=1e-10,

        maxiter=max(1000, n * 5)
    )

    return projection_to_map(

        values[-1],

        vectors[:, -1],

        h, w
    )

EIGENCAM_STATS = {

    "iterative_calls": 0,

    "fallback_calls": 0
}


def compute_eigencam(activation):

    EIGENCAM_STATS["iterative_calls"] += 1

    try:

        result = eigencam_iterative(
            activation
        )

        if not np.isfinite(result).all():

            raise FloatingPointError(
                "Non-finite EigenCAM result."
            )

        return result

    except (

        ArpackNoConvergence,

        ArpackError,

        np.linalg.LinAlgError,

        FloatingPointError
    ):

        EIGENCAM_STATS["fallback_calls"] += 1

        return compute_eigencam_original(
            activation
        )




def compute_native_maps(
    activation,
    gradient
):

    a = activation.float()

    g = gradient.float()

    assert a.shape == g.shape

    assert a.ndim == 3

    assert torch.isfinite(a).all()

    assert torch.isfinite(g).all()

    maps = {}

    # ------------------------------------------------
    # Grad-CAM
    # ------------------------------------------------

    weights = g.mean(

        dim=(1, 2),

        keepdim=True
    )

    maps["GRADCAM"] = (

        weights * a

    ).sum(dim=0).relu()

    # ------------------------------------------------
    # Practical first-gradient Grad-CAM++ formulation.
    # ------------------------------------------------

    g2 = g.square()

    g3 = g2 * g

    sum_a = a.sum(

        dim=(1, 2),

        keepdim=True
    )

    denominator = (

        2.0 * g2

        + sum_a * g3
    )

    safe = denominator.abs() > EPS

    safe_denominator = torch.where(

        safe,

        denominator,

        torch.ones_like(denominator)
    )

    alpha = torch.where(

        safe,

        g2 / safe_denominator,

        torch.zeros_like(g2)
    )

    weights = (

        alpha * g.relu()

    ).sum(

        dim=(1, 2),

        keepdim=True
    )

    maps["GRADCAM_PLUS_PLUS"] = (

        weights * a

    ).sum(dim=0).relu()

    # ------------------------------------------------
    # LayerCAM
    # ------------------------------------------------

    maps["LAYERCAM"] = (

        g.relu() * a

    ).sum(dim=0).relu()

    # ------------------------------------------------
    # HiResCAM
    # ------------------------------------------------

    maps["HIRESCAM"] = (

        g * a

    ).sum(dim=0).relu()

    output = {}

    for name, cam in maps.items():

        output[name] = normalize_map(

            cam.detach().cpu().numpy()
        )

    # ------------------------------------------------
    # EigenCAM
    # ------------------------------------------------

    output["EIGENCAM"] = compute_eigencam(

        a.detach().cpu().numpy()
    )

    assert set(output) == set(CAM_METHODS)

    return output


class HeterogeneousCAM:

    def __init__(
        self,
        model,
        architecture,
        model_id,
        image_size,
        device="cuda:0"
    ):

        self.model = model

        self.architecture = architecture

        self.model_id = model_id

        self.image_size = int(image_size)

        self.device = torch.device(device)

        self.model.eval()

        self.model.float()

        self.layer_paths = LAYER_REGISTRY[
            architecture
        ].copy()

        self.activations = {}

        self.hooks = []

        for name, path in self.layer_paths.items():

            module = resolve_module(
                self.model,
                path
            )

            handle = module.register_forward_hook(

                self.make_hook(name)
            )

            self.hooks.append(handle)


    def make_hook(self, name):

        def hook(module, inputs, output):

            if not isinstance(output, torch.Tensor):

                raise TypeError(

                    f"Unexpected layer output: {name}"
                )

            self.activations[name] = output

        return hook


    def predict(
        self,
        image,
        output_size=(256, 256)
    ):

        if isinstance(image, (str, bytes)):

            with Image.open(image) as im:

                assert im.getexif().get(274, 1) == 1

                image = im.convert("RGB")

        elif isinstance(image, np.ndarray):

            image = Image.fromarray(
                image
            ).convert("RGB")

        else:

            image = image.convert("RGB")

        geometry = preprocessing_geometry(

            image,

            self.model_id,

            self.image_size
        )

        tensor = prepare_model_image(

            image,

            self.model_id,

            self.image_size
        )

        tensor = tensor.unsqueeze(0).to(

            self.device,

            dtype=torch.float32
        )

        tensor.requires_grad_(True)

        self.activations.clear()

        self.model.zero_grad(
            set_to_none=True
        )

        synchronize(self.device)

        started = time.perf_counter()

        with torch.enable_grad():

            logits = self.model(tensor)

            assert logits.numel() == 1

            logit = logits.reshape(-1)[0]

            layers = [

                self.activations[name]

                for name in self.layer_paths
            ]

            gradients = torch.autograd.grad(

                outputs=logit,

                inputs=layers,

                retain_graph=False,

                create_graph=False,

                allow_unused=False
            )

        synchronize(self.device)

        gradient_ms = (

            time.perf_counter() - started

        ) * 1000

        probability = float(

            torch.sigmoid(
                logit.detach()
            ).cpu()
        )

        raw_logit = float(
            logit.detach().cpu()
        )

        maps = {}

        layer_info = {}

        map_start = time.perf_counter()

        for (name, activation), gradient in zip(

            self.activations.items(),

            gradients
        ):

            a = to_nchw(

                activation.detach(),

                self.architecture
            )[0]

            g = to_nchw(

                gradient.detach(),

                self.architecture
            )[0]

            assert a.shape == g.shape

            native = compute_native_maps(

                a,

                g
            )

            layer_info[name] = {

                "path": self.layer_paths[name],

                "shape_nchw": [

                    1, *list(a.shape)
                ],

                "activation_abs_mean":

                    float(a.abs().mean().cpu()),

                "gradient_abs_mean":

                    float(g.abs().mean().cpu()),

                "gradient_abs_max":

                    float(g.abs().max().cpu())
            }

            for method, cam in native.items():

                key = f"{name}__{method}"

                maps[key] = restore_original_coordinates(

                    cam,

                    geometry,

                    output_size=output_size
                )

        synchronize(self.device)

        map_ms = (

            time.perf_counter() - map_start

        ) * 1000

        self.activations.clear()

        del layers, gradients, logits, logit, tensor

        return {

            "model_id": self.model_id,

            "architecture": self.architecture,

            "probability": probability,

            "logit": raw_logit,

            "geometry": geometry,

            "layer_info": layer_info,

            "maps": maps,

            "gradient_ms": gradient_ms,

            "map_ms": map_ms,

            "total_ms": gradient_ms + map_ms
        }


    def close(self):

        for handle in self.hooks:

            handle.remove()

        self.hooks.clear()

        self.activations.clear()

        self.model = None

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()
