import gc

import torch
import torch.nn as nn
from torchvision.models import densenet161


IMAGE_SIZE = 320
BATCH_SIZES = [4, 8]


print()
print("=" * 90)
print("DENSENET161 GPU TRAINING MEMORY BENCHMARK")
print("=" * 90)

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print(
    "VRAM:",
    round(
        torch.cuda.get_device_properties(0).total_memory
        / 1024**3,
        2,
    ),
    "GB",
)

print()
print("Image size:", IMAGE_SIZE, "x", IMAGE_SIZE)
print()


for batch_size in BATCH_SIZES:

    print("-" * 90)
    print("BATCH SIZE:", batch_size)

    gc.collect()
    torch.cuda.empty_cache()

    try:

        # ----------------------------------------------------
        # MODELIS
        # ----------------------------------------------------

        model = densenet161(
            weights=None
        )

        model.classifier = nn.Linear(
            model.classifier.in_features,
            1,
        )

        model = model.cuda()
        model.train()


        # ----------------------------------------------------
        # OPTIMIZER
        # ----------------------------------------------------

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=1e-4,
            weight_decay=1e-4,
        )


        # ----------------------------------------------------
        # FAKE BATCH
        #
        # 3 kanalai, nes ImageNet pretrained DenseNet161
        # naudos RGB įvestį.
        # ----------------------------------------------------

        x = torch.randn(
            batch_size,
            3,
            IMAGE_SIZE,
            IMAGE_SIZE,
            device="cuda",
        )

        y = torch.randint(
            0,
            2,
            (
                batch_size,
                1,
            ),
            device="cuda",
            dtype=torch.float32,
        )


        criterion = (
            nn.BCEWithLogitsLoss()
        )

        scaler = torch.amp.GradScaler(
            "cuda"
        )


        torch.cuda.reset_peak_memory_stats()


        # ----------------------------------------------------
        # VIENAS REALUS TRAINING STEP
        # ----------------------------------------------------

        optimizer.zero_grad(
            set_to_none=True
        )


        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):

            logits = model(
                x
            )

            loss = criterion(
                logits,
                y,
            )


        scaler.scale(
            loss
        ).backward()

        scaler.step(
            optimizer
        )

        scaler.update()


        torch.cuda.synchronize()


        # ----------------------------------------------------
        # MEMORY
        # ----------------------------------------------------

        allocated = (
            torch.cuda
            .max_memory_allocated()
            / 1024**3
        )

        reserved = (
            torch.cuda
            .max_memory_reserved()
            / 1024**3
        )


        print(
            "RESULT: OK"
        )

        print(
            "Loss:",
            round(
                loss.item(),
                4,
            ),
        )

        print(
            "Peak allocated:",
            round(
                allocated,
                2,
            ),
            "GB",
        )

        print(
            "Peak reserved:",
            round(
                reserved,
                2,
            ),
            "GB",
        )


        # ----------------------------------------------------
        # CLEANUP
        # ----------------------------------------------------

        del model
        del optimizer
        del x
        del y
        del logits
        del loss
        del criterion
        del scaler

        gc.collect()
        torch.cuda.empty_cache()


    except torch.OutOfMemoryError:

        print(
            "RESULT: CUDA OUT OF MEMORY"
        )

        gc.collect()
        torch.cuda.empty_cache()


print()
print("=" * 90)
print("BENCHMARK DONE")
print("=" * 90)