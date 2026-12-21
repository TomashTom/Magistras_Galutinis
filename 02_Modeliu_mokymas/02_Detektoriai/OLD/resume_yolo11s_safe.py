from pathlib import Path
import multiprocessing
import os

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


ROOT = Path(__file__).resolve().parent

RUN_DIR = (
    ROOT
    / "models"
    / "fracture_yolo11"
    / "fracture_yolo11s_v2"
)

CHECKPOINT = RUN_DIR / "weights" / "last.pt"


class SafeCheckpointTrainer(DetectionTrainer):
    """Išsaugo kontrolinį tašką per laikiną failą."""

    def save_model(self):
        import io

        buffer = io.BytesIO()

        checkpoint = {
            "epoch": self.epoch,
            "best_fitness": self.best_fitness,
            "model": None,
            "ema": self.ema.ema,
            "updates": self.ema.updates,
            "optimizer": self.optimizer.state_dict(),
            "train_args": vars(self.args),
            "train_metrics": self.metrics,
            "train_results": self.read_results_csv(),
            "date": __import__("datetime").datetime.now().isoformat(),
            "version": __import__("ultralytics").__version__,
        }

        torch.save(checkpoint, buffer)
        data = buffer.getvalue()

        last_path = Path(self.last)
        temp_path = last_path.with_suffix(".pt.tmp")

        with open(temp_path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_path, last_path)

        if self.best_fitness == self.fitness:
            best_path = Path(self.best)
            best_temp = best_path.with_suffix(".pt.tmp")

            with open(best_temp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())

            os.replace(best_temp, best_path)


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU neaptiktas.")

    print("=" * 60)
    print("YOLO11s – SAUGUS MOKYMO PRATĘSIMAS")
    print("=" * 60)
    print(f"Kontrolinis taškas: {CHECKPOINT}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    model = YOLO(str(CHECKPOINT))

    model.train(
        resume=True,
        trainer=SafeCheckpointTrainer,
    )

    print("\nYOLO11s mokymas baigtas.")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()