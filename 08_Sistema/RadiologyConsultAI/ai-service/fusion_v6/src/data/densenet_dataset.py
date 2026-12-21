from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode


# ============================================================
# KELIAI
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = PROJECT_ROOT.parent / "data" / "raw"

SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / "densenet161_new_baseline"

SPLIT_FILES = {
    "train":
        SPLIT_DIR / "train.csv",

    "val":
        SPLIT_DIR / "val.csv",

    "test":
        SPLIT_DIR / "test.csv",

    "secondary_evaluation":
        SPLIT_DIR / "secondary_evaluation.csv",
}


# ============================================================
# KONFIGŪRACIJA
# ============================================================

IMAGE_SIZE = 320

SEED = 20261003

IMAGENET_MEAN = (
    0.485,
    0.456,
    0.406,
)

IMAGENET_STD = (
    0.229,
    0.224,
    0.225,
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything(seed=SEED):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):

    worker_seed = (
        torch.initial_seed()
        % 2**32
    )

    np.random.seed(
        worker_seed
    )

    random.seed(
        worker_seed
    )


# ============================================================
# RESIZE + PADDING
#
# Vaizdo proporcijos NEIŠTEMPIAMOS.
#
# Pvz.:
# 512 x 300
#       ↓
# proporcingas sumažinimas
#       ↓
# 320 x ~188
#       ↓
# juodas padding
#       ↓
# 320 x 320
# ============================================================

class ResizeWithPadding:

    def __init__(
        self,
        size=IMAGE_SIZE,
    ):

        self.size = size


    def __call__(
        self,
        image,
    ):

        return ImageOps.pad(
            image,
            (
                self.size,
                self.size,
            ),
            method=Image.Resampling.LANCZOS,
            color=(
                0,
                0,
                0,
            ),
            centering=(
                0.5,
                0.5,
            ),
        )


# ============================================================
# TRANSFORMACIJOS
# ============================================================

def get_train_transform():

    return transforms.Compose(
        [
            # Žastikaulio kairė/dešinė pusė
            # klasifikavimo užduočiai nėra klasė.
            transforms.RandomHorizontalFlip(
                p=0.5
            ),

            # Nedidelė rotacija.
            #
            # expand=True svarbu:
            # nenukerpame anatomijos kampuose.
            transforms.RandomRotation(
                degrees=5,
                interpolation=InterpolationMode.BILINEAR,
                expand=True,
                fill=0,
            ),

            # Tik po augmentacijos normalizuojame dydį.
            ResizeWithPadding(
                IMAGE_SIZE
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


def get_eval_transform():

    return transforms.Compose(
        [
            ResizeWithPadding(
                IMAGE_SIZE
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


# ============================================================
# DATASET
# ============================================================

class HumerusFractureDataset(
    Dataset
):

    LABEL_MAP = {
        "No fracture": 0,
        "Fracture": 1,
    }


    def __init__(
        self,
        csv_path,
        transform=None,
    ):

        self.csv_path = Path(
            csv_path
        )

        self.transform = transform

        self.df = pd.read_csv(
            self.csv_path,
            keep_default_na=False,
        )


        # ----------------------------------------------------
        # CSV VALIDACIJA
        # ----------------------------------------------------

        required_columns = {
            "canonical_source_ref",
            "class_label",
            "patient_id",
            "sha256",
        }

        missing_columns = (
            required_columns
            - set(
                self.df.columns
            )
        )

        if missing_columns:

            raise RuntimeError(
                f"{self.csv_path.name}: "
                f"trūksta stulpelių "
                f"{sorted(missing_columns)}"
            )


        invalid_labels = set(
            self.df["class_label"]
        ) - set(
            self.LABEL_MAP
        )

        if invalid_labels:

            raise RuntimeError(
                f"{self.csv_path.name}: "
                f"rastos nežinomos klasės: "
                f"{sorted(invalid_labels)}"
            )


        # ----------------------------------------------------
        # JEIGU YRA class_id – PATIKRINAME
        # ----------------------------------------------------

        if "class_id" in self.df.columns:

            expected_ids = (
                self.df["class_label"]
                .map(
                    self.LABEL_MAP
                )
            )

            actual_ids = pd.to_numeric(
                self.df["class_id"],
                errors="coerce",
            )

            bad = (
                expected_ids
                != actual_ids
            )

            if bad.any():

                raise RuntimeError(
                    f"{self.csv_path.name}: "
                    f"{int(bad.sum())} "
                    f"class_id/class_label neatitikimų."
                )


        # ----------------------------------------------------
        # SHA UNIKALUMAS
        # ----------------------------------------------------

        if self.df[
            "sha256"
        ].duplicated().any():

            raise RuntimeError(
                f"{self.csv_path.name}: "
                f"yra SHA256 dublikatų."
            )


    def __len__(
        self,
    ):

        return len(
            self.df
        )


    def __getitem__(
        self,
        index,
    ):

        row = self.df.iloc[
            index
        ]


        source_ref = (
            str(
                row[
                    "canonical_source_ref"
                ]
            )
            .replace(
                "\\",
                "/",
            )
        )


        image_path = (
            DATASET_ROOT
            / Path(
                source_ref
            )
        )


        if not image_path.exists():

            raise FileNotFoundError(
                image_path
            )


        # ----------------------------------------------------
        # VISADA RGB
        #
        # L grayscale:
        # tas pats intensyvumas nukopijuojamas į R/G/B.
        #
        # RGB:
        # paliekami 3 kanalai.
        # ----------------------------------------------------

        with Image.open(
            image_path
        ) as image:

            image = image.convert(
                "RGB"
            )


            if self.transform is not None:

                image = self.transform(
                    image
                )


        label = float(
            self.LABEL_MAP[
                row[
                    "class_label"
                ]
            ]
        )


        return {
            "image":
                image,

            "label":
                torch.tensor(
                    [label],
                    dtype=torch.float32,
                ),

            "patient_id":
                str(
                    row[
                        "patient_id"
                    ]
                ),

            "sha256":
                str(
                    row[
                        "sha256"
                    ]
                ),

            "source_ref":
                source_ref,
        }


# ============================================================
# DATASET FACTORY
# ============================================================

def create_datasets():

    datasets = {
        "train":
            HumerusFractureDataset(
                SPLIT_FILES[
                    "train"
                ],
                transform=get_train_transform(),
            ),

        "val":
            HumerusFractureDataset(
                SPLIT_FILES[
                    "val"
                ],
                transform=get_eval_transform(),
            ),

        "test":
            HumerusFractureDataset(
                SPLIT_FILES[
                    "test"
                ],
                transform=get_eval_transform(),
            ),

        "secondary_evaluation":
            HumerusFractureDataset(
                SPLIT_FILES[
                    "secondary_evaluation"
                ],
                transform=get_eval_transform(),
            ),
    }

    return datasets


# ============================================================
# DATALOADER FACTORY
# ============================================================

def create_dataloaders(
    batch_size=8,
    num_workers=0,
):

    seed_everything(
        SEED
    )


    datasets = create_datasets()


    generator = torch.Generator()

    generator.manual_seed(
        SEED
    )


    pin_memory = (
        torch.cuda.is_available()
    )


    loaders = {
        "train":
            DataLoader(
                datasets["train"],
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=pin_memory,
                worker_init_fn=seed_worker,
                generator=generator,
                drop_last=False,
            ),

        "val":
            DataLoader(
                datasets["val"],
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                worker_init_fn=seed_worker,
                drop_last=False,
            ),

        "test":
            DataLoader(
                datasets["test"],
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                worker_init_fn=seed_worker,
                drop_last=False,
            ),

        "secondary_evaluation":
            DataLoader(
                datasets[
                    "secondary_evaluation"
                ],
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                worker_init_fn=seed_worker,
                drop_last=False,
            ),
    }


    return (
        datasets,
        loaders,
    )


# ============================================================
# SANITY TEST
#
# Paleidus šį failą tiesiogiai:
#
# python src\data\densenet_dataset.py
#
# modelis NEMOKOMAS.
# Tikriname tik duomenų pipeline.
# ============================================================

if __name__ == "__main__":

    seed_everything(
        SEED
    )


    print()
    print("=" * 100)
    print("DENSENET161 DATA PIPELINE SANITY CHECK")
    print("=" * 100)

    print(
        "Image size:",
        IMAGE_SIZE,
    )

    print(
        "Batch size:",
        8,
    )

    print(
        "CUDA available:",
        torch.cuda.is_available(),
    )


    datasets, loaders = (
        create_dataloaders(
            batch_size=8,
            num_workers=0,
        )
    )


    expected_sizes = {
        "train": 633,
        "val": 136,
        "test": 136,
        "secondary_evaluation": 108,
    }


    print()
    print("DATASET SIZES")
    print("-" * 100)


    for name, dataset in datasets.items():

        size = len(
            dataset
        )

        print(
            f"{name:25s}: "
            f"{size}"
        )


        if (
            size
            != expected_sizes[name]
        ):

            raise RuntimeError(
                f"{name}: "
                f"tikėtasi "
                f"{expected_sizes[name]}, "
                f"bet rasta {size}."
            )


    print()
    print("CLASS COUNTS")
    print("-" * 100)


    for name, dataset in datasets.items():

        counts = (
            dataset.df[
                "class_label"
            ]
            .value_counts()
            .reindex(
                [
                    "Fracture",
                    "No fracture",
                ],
                fill_value=0,
            )
        )

        print()
        print(name)

        print(
            counts.to_string()
        )


    print()
    print("=" * 100)
    print("FIRST BATCH FROM EACH LOADER")
    print("=" * 100)


    for name, loader in loaders.items():

        batch = next(
            iter(
                loader
            )
        )


        images = batch[
            "image"
        ]

        labels = batch[
            "label"
        ]


        print()
        print(name)
        print("-" * 100)

        print(
            "Image tensor:",
            tuple(
                images.shape
            ),
        )

        print(
            "Image dtype:",
            images.dtype,
        )

        print(
            "Label tensor:",
            tuple(
                labels.shape
            ),
        )

        print(
            "Labels:",
            labels
            .view(-1)
            .tolist(),
        )

        print(
            "Tensor min:",
            round(
                float(
                    images.min()
                ),
                4,
            ),
        )

        print(
            "Tensor max:",
            round(
                float(
                    images.max()
                ),
                4,
            ),
        )

        print(
            "First patient:",
            batch[
                "patient_id"
            ][0],
        )

        print(
            "First SHA:",
            batch[
                "sha256"
            ][0],
        )


        expected_shape = (
            images.shape[0],
            3,
            IMAGE_SIZE,
            IMAGE_SIZE,
        )


        if (
            tuple(
                images.shape
            )
            != expected_shape
        ):

            raise RuntimeError(
                f"{name}: "
                f"neteisingas tensor shape "
                f"{tuple(images.shape)}"
            )


        if labels.ndim != 2:

            raise RuntimeError(
                f"{name}: "
                f"neteisingas label tensor shape."
            )


        if labels.shape[1] != 1:

            raise RuntimeError(
                f"{name}: "
                f"label turi būti [B, 1]."
            )


    print()
    print("=" * 100)
    print("DATA PIPELINE PASSED")
    print("=" * 100)