"""
modal_train.py — corre entrenar.py en una GPU NVIDIA T4 de Modal, sin duplicar la receta.

El entrenamiento se ejecuta como subproceso con los mismos flags de entrenar.py (batch,
épocas, semilla, KD, checkpoints, reproducible); este archivo sólo aporta la GPU, la imagen
mínima y el volumen persistente. La cuantización y la evaluación oficial siguen siendo
locales en CPU con evaluar.py.

Convención de nombres: el flag local `--temperature` se traduce al `--T` de entrenar.py
(Modal/Click no puede exponer `--T` sin romper el paso de argumentos).

Dataset y artefactos viven en el volumen `tp-cifar100-vol` montado en `/data`:
  - /data/datasets/cifar100.npz   (caché del dataset, se sube una sola vez)
  - /data/salidas/                (.pth, .onnx, .log.json y checkpoints)

La imagen incluye `onnx` porque entrenar.py exporta el .onnx al final de la corrida; no
incluye esp-ppq, onnxsim ni onnxruntime, que sólo usa el evaluador local.

Uso:
    modal run --detach tp_cifar100/modal_train.py \\
        --modelo resnet20_w10_20_40 --epocas 2 --nombre modal_smoke

    modal run --detach tp_cifar100/modal_train.py \\
        --modelo resnet20_w10_20_40 --epocas 200 \\
        --teacher baseline_resnet56.pth --temperature 2 --alpha 0.5 \\
        --nombre resnet20_w10_20_40_kd_t2a05_e200_s0_gpu

    # Retomar una corrida cortada desde el checkpoint del volumen:
    modal run --detach tp_cifar100/modal_train.py \\
        --modelo resnet20_w10_20_40 --epocas 200 \\
        --teacher baseline_resnet56.pth --temperature 2 --alpha 0.5 \\
        --nombre resnet20_w10_20_40_kd_t2a05_e200_s0_gpu \\
        --resumir /data/salidas/resnet20_w10_20_40_kd_t2a05_e200_s0_gpu.ckpt.pth

    # Bajar artefactos y evaluar localmente en CPU:
    modal volume get tp-cifar100-vol /salidas/<nombre>.onnx tp_cifar100/salidas/
    modal volume get tp-cifar100-vol /salidas/<nombre>.pth tp_cifar100/salidas/
    modal volume get tp-cifar100-vol /salidas/<nombre>.log.json tp_cifar100/salidas/
    cd tp_cifar100
    uv run python evaluar.py salidas/<nombre>.onnx --json salidas/<nombre>.eval.json
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "tp-cifar100"
VOLUME_NAME = "tp-cifar100-vol"
REMOTE_DIR = Path("/root/tp_cifar100")
REMOTE_DATA = Path("/data/datasets")
REMOTE_SALIDAS = Path("/data/salidas")
LOCAL_DIR = Path(__file__).resolve().parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy>=1.24", "pyarrow>=14", "pillow>=10", "onnx>=1.14")
    .add_local_file(LOCAL_DIR / "entrenar.py", str(REMOTE_DIR / "entrenar.py"))
    .add_local_file(LOCAL_DIR / "datos.py", str(REMOTE_DIR / "datos.py"))
    .add_local_file(LOCAL_DIR / "modelos.py", str(REMOTE_DIR / "modelos.py"))
    .add_local_file(LOCAL_DIR / "baseline_resnet56.pth", str(REMOTE_DIR / "baseline_resnet56.pth"))
)


def _normalizar_ruta(ruta: str, base: Path) -> str:
    """Deja absolutas las rutas relativas del CLI para que el volumen y el teacher existan."""
    path = Path(ruta)
    return str(path if path.is_absolute() else base / path)


@app.function(image=image, gpu="T4", volumes={"/data": vol}, timeout=2 * 60 * 60)
def entrenar_remoto(cli_args: list[str]) -> None:
    """Ejecuta entrenar.py con los flags recibidos y commitea el volumen pase lo que pase."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Modal no asignó una GPU: torch.cuda.is_available() es False")
    device_name = torch.cuda.get_device_name(0)
    print(f"[modal] CUDA disponible: {device_name}", flush=True)
    if "T4" not in device_name:
        raise RuntimeError(f"Se esperaba una NVIDIA T4 y Modal asignó: {device_name}")

    REMOTE_DATA.mkdir(parents=True, exist_ok=True)
    REMOTE_SALIDAS.mkdir(parents=True, exist_ok=True)

    env = {**os.environ, "TP_CIFAR100_DATA": str(REMOTE_DATA)}
    cmd = [sys.executable, str(REMOTE_DIR / "entrenar.py"), *cli_args, "--salidas", str(REMOTE_SALIDAS)]
    print("[modal] comando: " + " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, cwd=str(REMOTE_DIR), env=env, check=True)
    finally:
        vol.commit()
        print("[modal] volumen commiteado", flush=True)


@app.local_entrypoint()
def main(
    modelo: str,
    epocas: int = 200,
    lr: float = 0.1,
    wd: float = 5e-4,
    bs: int = 128,
    teacher: str = "",
    alpha: float = 0.9,
    temperature: float = 4.0,
    seed: int = 0,
    nombre: str = "",
    resumir: str = "",
    ckpt_cada: int = 10,
) -> None:
    """Arma el CLI de entrenar.py con los defaults de la receta y lo lanza en la T4."""
    args = [
        modelo,
        "--epocas", str(epocas),
        "--lr", str(lr),
        "--wd", str(wd),
        "--bs", str(bs),
        "--alpha", str(alpha),
        "--T", str(temperature),
        "--seed", str(seed),
        "--ckpt-cada", str(ckpt_cada),
    ]
    if nombre:
        args += ["--nombre", nombre]
    if teacher:
        args += ["--teacher", _normalizar_ruta(teacher, REMOTE_DIR)]
    if resumir:
        args += ["--resumir", _normalizar_ruta(resumir, REMOTE_SALIDAS)]
    entrenar_remoto.remote(args)
