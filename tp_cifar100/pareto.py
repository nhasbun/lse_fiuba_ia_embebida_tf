"""
pareto.py — gráfico de la frontera de Pareto "accuracy int8 vs tamaño del .espdl".

Usa los resultados oficiales de evaluar.py de los modelos entregados (baseline y
los tres niveles), que están cargados a mano en MEDICIONES. La fuente es la
salida de evaluar.py copiada en README.md y ENUNCIADO.md: si se vuelve a medir un
modelo, hay que actualizar esos números. Dibuja:

  * un punto por modelo: accuracy int8 (eje Y) contra tamaño del .espdl (eje X);
  * la frontera de Pareto uniendo los modelos que no son dominados: no hay otro
    modelo a la vez más chico y más preciso (maximizar accuracy, minimizar tamaño).

Uso:
    uv run --with matplotlib python pareto.py                  # salidas/pareto/pareto.png
    uv run --with matplotlib python pareto.py -o figura.png
"""

from __future__ import annotations

import argparse
import itertools
from matplotlib.lines import Line2D
import sys
from dataclasses import dataclass
from pathlib import Path

AQUI = Path(__file__).resolve().parent
SALIDAS = AQUI / "salidas" / "pareto"

COLORES = {
    "baseline_resnet56": "#7f8c8d",
    "bronce": "#b87333",
    "plata": "#7f8c9b",
    "oro": "#d4a017",
}


@dataclass(frozen=True)
class Medicion:
    """Resultado oficial de evaluar.py para un modelo."""

    nombre: str
    pesos_kb: float
    acc_int8: float
    acc_float: float

    @property
    def acc_pct(self) -> float:
        return self.acc_int8


MEDICIONES = [
    Medicion("baseline_resnet56", pesos_kb=949.0, acc_int8=71.83, acc_float=72.06),
    Medicion("bronce", pesos_kb=148.7, acc_int8=63.21, acc_float=64.13),
    Medicion("plata", pesos_kb=127.7, acc_int8=63.24, acc_float=64.04),
    Medicion("oro", pesos_kb=46.9, acc_int8=54.34, acc_float=56.39),
]


def frontera_pareto(mediciones: list[Medicion]) -> list[Medicion]:
    """Modelos no dominados (menos bytes y más accuracy es mejor), de menor a mayor tamaño."""
    mejor = -1.0
    optimos = []
    for m in sorted(mediciones, key=lambda m: (m.pesos_kb, -m.acc_int8)):
        if m.acc_int8 > mejor:
            optimos.append(m)
            mejor = m.acc_int8
    return optimos


def graficar(mediciones: list[Medicion], ruta_figura: Path) -> None:
    """Dibuja todos los puntos y une con una escalera la frontera de Pareto."""
    import matplotlib.pyplot as plt

    optimos = frontera_pareto(mediciones)
    nombres_optimos = {m.nombre for m in optimos}

    fig, ax = plt.subplots(figsize=(10, 6.5))
    if len(optimos) > 1:
        xs = [m.pesos_kb for m in optimos]
        ys = [m.acc_pct for m in optimos]
        ax.step(xs, ys, where="post", color="#2c3e50", linestyle="--", linewidth=1.5, zorder=1)

    # Etiquetas: la de mayor tamaño va a la izquierda (para no salirse del gráfico) y las
    # de modelos casi superpuestos se alternan arriba / abajo para que no se pisen.
    ordenados = sorted(mediciones, key=lambda m: (-m.acc_pct, m.pesos_kb))
    mas_grande = max(mediciones, key=lambda m: m.pesos_kb).nombre
    rango_x = max(m.pesos_kb for m in mediciones)
    cercanos = set()
    for a, b in itertools.combinations(ordenados, 2):
        if abs(a.pesos_kb - b.pesos_kb) < 0.03 * rango_x and abs(a.acc_pct - b.acc_pct) < 1.5:
            cercanos.update((a.nombre, b.nombre))
    # Puntos: llenos con borde negro los de la frontera, huecos los dominados.
    for m in mediciones:
        es_optimo = m.nombre in nombres_optimos
        ax.scatter(m.pesos_kb, m.acc_pct, s=140, zorder=3,
                   facecolor=COLORES.get(m.nombre, "#3498db") if es_optimo else "none",
                   edgecolor="black" if es_optimo else COLORES.get(m.nombre, "#3498db"),
                   linewidth=1.5 if es_optimo else 2, linestyle="-" if es_optimo else "--",
                   label=f"{m.nombre}  ({m.acc_pct:.2f} %, {m.pesos_kb:.1f} KB)")
        if m.nombre == mas_grande:
            xytext, ha, va = (-10, 10), "right", "bottom"
        elif m.nombre in cercanos:
            arriba = ordenados.index(m) % 2 == 0
            xytext, ha, va = (10, 10 if arriba else -10), "left", "bottom" if arriba else "top"
        else:
            xytext, ha, va = (10, 10), "left", "bottom"
        ax.annotate(f"{m.nombre}\n{m.acc_pct:.2f} % · {m.pesos_kb:.1f} KB",
                    (m.pesos_kb, m.acc_pct), textcoords="offset points", xytext=xytext,
                    ha=ha, va=va, fontsize=9)

    ax.set_xlabel("Tamaño del modelo int8 (.espdl, KB en flash)  →  menor es mejor")
    ax.set_ylabel("Accuracy top-1 int8 simulada (%)  →  mayor es mejor")
    ax.set_title("Frontera de Pareto: accuracy int8 vs tamaño del .espdl (CIFAR-100, ESP32-S3)")
    ax.grid(True, linestyle=":", alpha=0.6)
    # Leyenda con los mismos símbolos que los puntos, más una entrada por regla.
    handles, labels = ax.get_legend_handles_labels()
    estilo = [Line2D([], [], marker="o", linestyle="-", markerfacecolor="#888888",
                     markeredgecolor="black", markersize=10, label="Lleno: está en la frontera"),
              Line2D([], [], marker="o", linestyle="--", markerfacecolor="none",
                     markeredgecolor="#888888", markersize=10, label="Hueco: dominado por otro modelo")]
    ax.legend(handles=handles + estilo, loc="lower right", fontsize=8.5, title="Modelos", title_fontsize=9)
    ax.margins(x=0.12, y=0.12)
    fig.tight_layout()
    ruta_figura.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_figura, dpi=150)
    print(f"Figura guardada en {ruta_figura}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--salida", type=Path, default=SALIDAS / "pareto.png", help="figura a generar")
    args = ap.parse_args()

    mediciones = MEDICIONES
    print(f"\n{'Modelo':<22}{'espdl (KB)':>12}{'int8 (%)':>10}{'float (%)':>11}   Frontera")
    optimos = {m.nombre for m in frontera_pareto(mediciones)}
    for m in mediciones:
        print(f"{m.nombre:<22}{m.pesos_kb:>12.1f}{m.acc_pct:>10.2f}{m.acc_float:>11.2f}   "
              f"{'sí' if m.nombre in optimos else 'no'}")

    graficar(mediciones, args.salida)
    return 0


if __name__ == "__main__":
    sys.exit(main())
