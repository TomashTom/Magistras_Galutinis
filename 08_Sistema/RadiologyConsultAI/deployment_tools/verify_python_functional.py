import sys
import json
import site
import time
import platform
import importlib
from pathlib import Path
from datetime import datetime

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
TARGET = APP / "ai-service/.venv"

inventory = json.loads(
    (TOOLS / "python_environment_inventory.json")
    .read_text(encoding="utf-8-sig")
)

installation = json.loads(
    (TOOLS / "python_runtime_installation.json")
    .read_text(encoding="utf-8-sig")
)

SOURCE = Path(
    inventory["source_environment"]
).resolve()

assert installation["status"] == "PASS"
assert Path(sys.prefix).resolve() == TARGET.resolve()
assert platform.python_version() == "3.12.10"
assert site.ENABLE_USER_SITE is False
assert sys.flags.optimize == 0

print("=" * 65)
print("11.93.6.6 - PYTHON AND CUDA FUNCTIONAL VERIFICATION")
print("=" * 65)

started = time.perf_counter()

print("\n[1] LIBRARY IMPORT VERIFICATION")

modules = [
    "torch",
    "torchvision",
    "ultralytics",
    "fastapi",
    "uvicorn",
    "python_multipart",
    "numpy",
    "cv2",
    "PIL",
    "matplotlib",
    "scipy",
    "pandas",
    "sklearn",
    "joblib",
    "requests",
    "yaml",
    "pydantic"
]

imported = {}

for name in modules:

    module = importlib.import_module(name)

    path = Path(module.__file__).resolve()

    assert path.is_relative_to(
        TARGET.resolve()
    ), f"External module: {name}: {path}"

    imported[name] = str(path)

    print(name, "| LOCAL | PASS")

print("\n[2] CUDA VERIFICATION")

import torch
import torchvision

assert torch.__version__ == "2.11.0+cu128"
assert torchvision.__version__ == "0.26.0+cu128"
assert torch.version.cuda == "12.8"
assert torch.cuda.is_available()

device = torch.device("cuda:0")

torch.cuda.init()

assert torch.cuda.device_count() > 0

torch.cuda.set_device(0)

warmup = torch.zeros(1, device=device)

torch.cuda.synchronize(0)

del warmup

torch.cuda.reset_peak_memory_stats(0)

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(device))
print("cuDNN:", torch.backends.cudnn.version())

gpu_memory = (
    torch.cuda.get_device_properties(device).total_memory
    / 1024**3
)

print("GPU memory GiB:", round(gpu_memory, 2))

print("\n[3] GPU COMPUTATION TESTS")

checks = {}

# Matrix multiplication

a = torch.tensor(
    [[1., 2.], [3., 4.]],
    device=device
)

b = a @ a

expected = torch.tensor(
    [[7., 10.], [15., 22.]],
    device=device
)

assert torch.allclose(b, expected)

checks["cuda_matrix_multiplication"] = True

print("CUDA matrix multiplication: PASS")

# CNN forward and backward

torch.manual_seed(42)

model = torch.nn.Sequential(
    torch.nn.Conv2d(3, 8, 3, padding=1),
    torch.nn.ReLU(),
    torch.nn.AdaptiveAvgPool2d(1),
    torch.nn.Flatten(),
    torch.nn.Linear(8, 2)
).to(device)

x = torch.randn(
    1, 3, 64, 64,
    device=device,
    requires_grad=True
)

y = model(x)

assert y.shape == (1, 2)
assert torch.isfinite(y).all()

checks["cnn_forward"] = True

print("CNN forward: PASS")

y[0, 1].backward()

assert x.grad is not None
assert torch.isfinite(x.grad).all()
assert x.grad.abs().sum().item() > 0

checks["cnn_backward"] = True

print("CNN backward / gradient: PASS")

# Torchvision CUDA NMS

boxes = torch.tensor(
    [
        [0., 0., 100., 100.],
        [5., 5., 95., 95.],
        [200., 200., 250., 250.]
    ],
    device=device
)

scores = torch.tensor(
    [0.95, 0.80, 0.70],
    device=device
)

keep = torchvision.ops.nms(
    boxes,
    scores,
    0.5
)

assert keep.cpu().tolist() == [0, 2]

checks["torchvision_cuda_nms"] = True

print("Torchvision CUDA NMS: PASS")

torch.cuda.synchronize()

print("\n[4] IMAGE AND SCIENTIFIC LIBRARIES")

import numpy as np
import cv2

from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import accuracy_score

image = np.zeros(
    (64, 64, 3),
    dtype=np.uint8
)

image[16:48, 16:48] = 255

resized = cv2.resize(image, (128, 128))

assert resized.shape == (128, 128, 3)

checks["opencv_resize"] = True

print("OpenCV resize: PASS")

pil_image = Image.fromarray(resized)

assert pil_image.size == (128, 128)

checks["pillow_conversion"] = True

print("Pillow / NumPy conversion: PASS")

filtered = gaussian_filter(
    image[:, :, 0].astype(np.float32),
    sigma=1.0
)

assert filtered.shape == (64, 64)
assert np.isfinite(filtered).all()

checks["scipy_filter"] = True

print("SciPy Gaussian filter: PASS")

accuracy = accuracy_score(
    [0, 1, 1, 0],
    [0, 1, 0, 0]
)

assert abs(accuracy - 0.75) < 1e-12

checks["sklearn_metrics"] = True

print("Scikit-learn metrics: PASS")

print("\n[5] ENVIRONMENT ISOLATION")

source_paths = [
    value for value in sys.path
    if value and Path(value).resolve().is_relative_to(
        SOURCE
    )
]

source_modules = []

for name, module in list(sys.modules.items()):

    path = getattr(module, "__file__", None)

    if path and Path(path).resolve().is_relative_to(
        SOURCE
    ):
        source_modules.append(name)

assert not source_paths, source_paths
assert not source_modules, source_modules

print("Original .venv paths:", len(source_paths))
print("Original .venv modules:", len(source_modules))
print("Local environment isolation: PASS")

elapsed = time.perf_counter() - started

peak_memory = (
    torch.cuda.max_memory_allocated(device)
    / 1024**2
)

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "python_executable": sys.executable,
    "python_version": platform.python_version(),
    "torch_version": torch.__version__,
    "torchvision_version": torchvision.__version__,
    "cuda_version": torch.version.cuda,
    "cudnn_version": torch.backends.cudnn.version(),
    "gpu": torch.cuda.get_device_name(device),
    "gpu_memory_gib": gpu_memory,
    "peak_gpu_allocated_mib": peak_memory,
    "imported_modules": imported,
    "functional_checks": checks,
    "source_environment_paths": source_paths,
    "source_environment_modules": source_modules,
    "elapsed_seconds": elapsed,
    "cuda_runtime_verified": True,
    "fusion_regression_completed": False,
    "fastapi_regression_completed": False
}

output = TOOLS / "python_functional_verification.json"

output.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

installation["cuda_runtime_verified"] = True
installation["functional_verification_completed"] = True

(TOOLS / "python_runtime_installation.json").write_text(
    json.dumps(installation, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Library imports:", len(imported), "/ 17 PASS")
print("Functional checks:", len(checks), "/ 8 PASS")
print("CUDA execution: PASS")
print("Peak GPU memory MiB:", round(peak_memory, 2))
print("Elapsed seconds:", round(elapsed, 2))
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
