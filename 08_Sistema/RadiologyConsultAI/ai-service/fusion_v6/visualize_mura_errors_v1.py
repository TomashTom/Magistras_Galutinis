from pathlib import Path
import math

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image


EXP = (
    Path(r"C:\Users\smols\Documents\Magistras_v2")
    / "Magistras_Naujas_Nepriklausomas_Tyrimas"
)

SOURCE = (
    EXP
    / "results/ensemble_v1/mura_fracture_error_audit_v1"
)

OUT = (
    EXP
    / "results/ensemble_v1/mura_visual_review_v1"
)

GROUPS = {
    "01_difficult_cases": (
        "mura_difficult_fractures.csv"
    ),
    "02_w3_rescued": (
        "mura_w3_rescued_from_convnext.csv"
    ),
    "03_dense_e_rescued": (
        "mura_dense_e_rescued_from_w3.csv"
    ),
}

PROB_COLUMNS = {
    "DenseNet V3-E": "DenseNet_V3E_prob",
    "ConvNeXt": "ConvNeXt_prob",
    "Swin-Tiny": "SwinTiny_prob",
    "Ensemble W3": "W3_prob",
}


def find_image_path(row):

    candidates = [
        "canonical_source_ref",
        "image_path",
        "path",
    ]

    for column in candidates:

        if column not in row.index:
            continue

        value = row[column]

        if pd.isna(value):
            continue

        path = Path(str(value))

        if path.is_file():
            return path

        alternative = EXP.parent / path

        if alternative.is_file():
            return alternative

    raise FileNotFoundError(
        "Nepavyko rasti rentgenogramos. "
        f"SHA256: {row.get('sha256')}"
    )


def create_overview(csv_path, output_path, title):

    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    if output_path.exists():
        raise RuntimeError(
            f"Failas jau egzistuoja: {output_path}"
        )

    df = pd.read_csv(csv_path)

    if df.empty:
        print(
            "Tuscia grupe:",
            csv_path.name
        )
        return

    if df["sha256"].duplicated().any():
        raise RuntimeError(
            f"SHA256 dublikatai: {csv_path.name}"
        )

    for column in PROB_COLUMNS.values():

        if column not in df.columns:
            raise RuntimeError(
                f"Truksta stulpelio: {column}"
            )

    n = len(df)

    cols = min(3, n)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(5 * cols, 5.6 * rows),
        squeeze=False
    )

    axes = axes.flatten()

    for i, (_, row) in enumerate(df.iterrows()):

        ax = axes[i]

        image_path = find_image_path(row)

        with Image.open(image_path) as im:
            image = im.convert("L").copy()

        ax.imshow(
            image,
            cmap="gray"
        )

        ax.axis("off")

        lines = [
            f"Case {i+1:02d}",
            f"SHA: {str(row['sha256'])[:12]}",
        ]

        if "missed_model_count" in row.index:

            lines.append(
                "Missed models: "
                f"{int(row['missed_model_count'])}/4"
            )

        for model, column in PROB_COLUMNS.items():

            probability = float(row[column])

            if not np.isfinite(probability):
                raise RuntimeError(
                    "Neteisinga prognozes tikimybe"
                )

            if not 0 <= probability <= 1:
                raise RuntimeError(
                    "Tikimybe uz [0,1]"
                )

            lines.append(
                f"{model}: {probability:.3f}"
            )

        ax.set_title(
            "\n".join(lines),
            fontsize=10,
            loc="left",
            pad=10
        )

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        title,
        fontsize=17,
        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.97]
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"{title}: {n} images"
    )

    print(
        "Saved:",
        output_path
    )


def main():

    print("=" * 90)
    print("MURA-58 - VISUAL ERROR REVIEW")
    print("=" * 90)

    print("TEST-212: NENAUDOJAMAS")

    if OUT.exists():
        raise RuntimeError(
            "Rezultatu katalogas jau egzistuoja. "
            "Nieko neperrasysime."
        )

    for filename in GROUPS.values():

        path = SOURCE / filename

        if not path.is_file():
            raise FileNotFoundError(path)

    OUT.mkdir(
        parents=True,
        exist_ok=False
    )

    for name, filename in GROUPS.items():

        create_overview(
            SOURCE / filename,
            OUT / f"{name}.jpg",
            name.replace("_", " ").upper()
        )

    print("\n" + "=" * 90)
    print("VISUAL REVIEW PARUOSTAS")
    print("=" * 90)

    print("Rezultatu katalogas:", OUT)

    print("\nSugeneruota:")
    print("01_difficult_cases.jpg")
    print("02_w3_rescued.jpg")
    print("03_dense_e_rescued.jpg")

    print("\nModeliu svoriai nepakeisti.")
    print("TEST-212 nepanaudotas.")


if __name__ == "__main__":
    main()

