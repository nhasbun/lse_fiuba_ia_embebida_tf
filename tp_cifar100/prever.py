"""
prever.py — exporta modelos SIN entrenar para verificar su arquitectura antes de gastar entrenamiento.

Para cada nombre de modelos.CONFIGS construye la red con pesos al azar y la exporta con la
interfaz del TP (entrada [1,3,32,32], opset 13) en salidas/_precheck/. No usa el dataset.
Las métricas las sigue calculando evaluar.py, que es la fuente de verdad:

    uv run python evaluar.py salidas/_precheck/<nombre>.onnx --rapido      # parámetros, MACs y pico
    uv run python evaluar.py salidas/_precheck/<nombre>.onnx --n-test 100 --sin-float   # tamaño real del .espdl

Uso:
    uv run python prever.py                                    # todas las CONFIGS
    uv run python prever.py resnet26_w8_16_32 resnet20_w10_20_40
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch.nn as nn

from modelos import CONFIGS, construir, exportar_onnx

SALIDAS = Path(__file__).resolve().parent / "salidas" / "_precheck"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modelos", nargs="*", default=sorted(CONFIGS), help="nombres de modelos.CONFIGS")
    args = ap.parse_args()

    desconocidos = [n for n in args.modelos if n not in CONFIGS]
    if desconocidos:
        ap.error(f"no están en CONFIGS: {desconocidos}")

    SALIDAS.mkdir(parents=True, exist_ok=True)
    for nombre in args.modelos:
        modelo = construir(nombre)
        capas_conv = sum(isinstance(m, nn.Conv2d) for m in modelo.modules())
        exportar_onnx(modelo, SALIDAS / f"{nombre}.onnx")
        print(f"{nombre}: {capas_conv} capas Conv -> {SALIDAS / f'{nombre}.onnx'}")
    print(f"\nMétricas: uv run python evaluar.py {SALIDAS}/<nombre>.onnx --rapido")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
