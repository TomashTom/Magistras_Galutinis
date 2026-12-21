from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps


ARCHITECTURES = {
    "DenseNet161": "densenet161",
    "ConvNeXt-Tiny": "convnext_tiny",
    "EfficientNetV2-S": "efficientnet_v2_s",
    "ResNet50": "resnet50",
    "Swin-Tiny": "swin_t",
}

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024**2), b""
        ):
            h.update(block)

    return h.hexdigest()


class ResizeWithPadding:

    def __init__(self, size):
        self.size = int(size)

    def __call__(self, image):

        return ImageOps.pad(
            image,
            (self.size, self.size),
            method=Image.Resampling.LANCZOS,
            color=(0, 0, 0),
            centering=(0.5, 0.5),
        )


def build_transform(image_size):

    return transforms.Compose([
        ResizeWithPadding(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=MEAN,
            std=STD
        ),
    ])


def build_model(architecture):

    if architecture == "DenseNet161":

        model = models.densenet161(
            weights=None
        )

        model.classifier = nn.Linear(
            model.classifier.in_features,
            1
        )

    elif architecture == "ConvNeXt-Tiny":

        model = models.convnext_tiny(
            weights=None
        )

        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features,
            1
        )

    elif architecture == "EfficientNetV2-S":

        model = models.efficientnet_v2_s(
            weights=None
        )

        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features,
            1
        )

    elif architecture == "ResNet50":

        model = models.resnet50(
            weights=None
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            1
        )

    elif architecture == "Swin-Tiny":

        model = models.swin_t(
            weights=None
        )

        model.head = nn.Linear(
            model.head.in_features,
            1
        )

    else:

        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

    return model


def read_state_dict(
    path,
    state_dict_key="model_state_dict"
):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if state_dict_key == "ROOT_STATE_DICT":

        state = checkpoint

    else:

        state = checkpoint[state_dict_key]

    clean = {
        str(k).removeprefix("module."): v
        for k, v in state.items()
    }

    return clean


def state_dict_sha256(state):

    h = hashlib.sha256()

    for name in sorted(state):

        tensor = (
            state[name]
            .detach()
            .cpu()
            .contiguous()
        )

        h.update(name.encode("utf-8"))

        h.update(
            str(tensor.dtype).encode("utf-8")
        )

        h.update(
            str(tuple(tensor.shape))
            .encode("utf-8")
        )

        h.update(
            tensor.reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )

    return h.hexdigest()


def load_model(
    architecture,
    weights_path,
    device="cuda:0",
    state_dict_key="model_state_dict",
    expected_sha256=None
):

    weights_path = Path(weights_path)

    if expected_sha256 is not None:

        actual = sha256_file(weights_path)

        if actual != expected_sha256:

            raise RuntimeError(
                f"Checkpoint SHA256 mismatch: "
                f"{weights_path}"
            )

    state = read_state_dict(
        weights_path,
        state_dict_key
    )

    state_hash = state_dict_sha256(state)

    model = build_model(architecture)

    model.load_state_dict(
        state,
        strict=True
    )

    del state

    model = model.to(device)

    model.eval()

    return model, state_hash


def read_image(image_path):

    with Image.open(image_path) as source:

        image = source.convert("RGB")

    return image


def prepare_image(
    image,
    image_size
):

    if isinstance(image, (str, Path)):

        image = read_image(image)

    elif isinstance(image, np.ndarray):

        image = Image.fromarray(image)

    image = image.convert("RGB")

    transform = build_transform(image_size)

    return transform(image)


def predict_batch(
    model,
    batch,
    device="cuda:0",
    use_amp=False
):

    batch = batch.to(
        device,
        non_blocking=True
    )

    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(
                use_amp
                and str(device).startswith("cuda")
            )
        ):

            output = model(batch)

        if (
            output.ndim != 2
            or output.shape[1] != 1
        ):

            raise RuntimeError(
                f"Invalid output shape: "
                f"{tuple(output.shape)}"
            )

        logits = output[:, 0].float()

        probabilities = torch.sigmoid(logits)

    return (
        logits.cpu().numpy(),
        probabilities.cpu().numpy()
    )



# Model-specific preprocessing verified against training source.

DIRECT_RESIZE_MODELS = {
    "IND_DenseNet_V2A",
    "IND_DenseNet_V2B",
}


def get_preprocessing_mode(model_id):

    if model_id in DIRECT_RESIZE_MODELS:
        return "DIRECT"

    return "PADDING"


def build_model_transform(model_id, image_size):

    mode = get_preprocessing_mode(model_id)

    if mode == "DIRECT":

        return transforms.Compose([
            transforms.Resize(
                (int(image_size), int(image_size)),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD)
        ])

    return build_transform(image_size)


def prepare_model_image(image, model_id, image_size):

    if isinstance(image, (str, Path)):
        image = read_image(image)

    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    return build_model_transform(
        model_id, image_size
    )(image.convert("RGB"))

