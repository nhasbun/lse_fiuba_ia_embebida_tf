<p style="text-align:center;"><img src="./img/fiuba_logo.png" alt="fiuba_logo" width="200"/></p>

# Inteligencia Artificial Embebida

_12 de diciembre de 2026, Nicolás Hasbún A._

Trabajo Final del curso **Inteligencia Artificial Embebida** del Laboratorio de Sistemas Embebidos
de la Universidad de Buenos Aires.

## Proposal

Les damos un modelo que clasifica imágenes de CIFAR-100 y que es demasiado grande y lento para un microcontrolador. Su trabajo es **comprimirlo** con las técnicas de la materia (cuantización, pruning, factorización, NAS, knowledge distillation, optimización algorítmica) hasta que entre en un **ESP32-S3** cumpliendo los requisitos de la aplicación.

Hay tres **niveles** de requisitos y la nota depende de cuántos alcancen: con los tres, un **10**. Además hay una **competencia**: entre los modelos que cumplen los requisitos de Bronce gana el más comprimido, y los tres mejores se llevan un premio.

No hace falta tener la placa. Todo se mide en la PC con **int8 simulado** (esp-ppq, el cuantizador oficial de Espressif para ESP-DL). El modelo ganador lo desplegamos en vivo en un ESP32-S3 el día de la presentación.

Ver detalles en [ENUNCIADO.md](./tp_cifar100/ENUNCIADO.md).

## Instructions

- Using the `uv` tool:
    - Inside `tp_cifar100` directory
    - Run `uv sync`
    - Run `uv run python evaluar.py mi_modelo.onnx [--rapido]`

## Informe de Avance

En esta sección vamos dejando un resumen ejecutivo de los objetivos alcanzados.

### Nivel Bronce

✅ Alcanzado con modelo resnet20_w10_20_40 + técnica de KD

Camino utilizado:

- Creamos el script `prever.py`. Sirve para tomar una red sin entrenar y vía `evaluar.py` ver los recursos que va a utilizar (parámetros, MACs, activaciones) y ver si calzan con los requerimientos de Bronce.

- Proponemos algunos modelos de características reducidas en `modelos.py`. Menos capas, menos bloques y menos anchos.

```python
    "resnet26_w8_16_32": resnet_cifar(4, anchos=(8, 16, 32)),
    "resnet26_w8_16_36": resnet_cifar(4, anchos=(8, 16, 36)),
    "resnet26_w8_16_40": resnet_cifar(4, anchos=(8, 16, 40)),
    "resnet20_w10_20_40": resnet_cifar(3, anchos=(10, 20, 40)),
    "resnet20_w10_20_44": resnet_cifar(3, anchos=(10, 20, 44)),
```

- Entrenamos una red `resnet26_w8_16_32` y evaluamos -> `Accuracy int8 (sim):   60.94 %` bajo el objetivo de Bronce

- Entrenamos una red `resnet20_w10_20_40` y evaluamos -> `Accuracy int8 (sim):   62.51 %` bajo el objetivo de Bronce (pero al límite).

- Entrenamos la misma red `resnet20_w10_20_40` usando **Knowledge Distillation**. Como teacher el `baseline_resnet56.onnx` entregado -> `Accuracy int8 (sim):   63.21 %` **Objetivo Cumplido**.

Reproducción:

```
# Candidato 1
uv run python entrenar.py resnet26_w8_16_32 --epocas 200 --nombre resnet26_w8_16_32_ce_e200_s0
uv run python evaluar.py salidas/resnet26_w8_16_32_ce_e200_s0.onnx --json salidas/resnet26_w8_16_32_ce_e200_s0.eval.json

# Candidato 2
uv run python entrenar.py resnet20_w10_20_40 --epocas 200 --nombre resnet20_w10_20_40_ce_e200_s0
uv run python evaluar.py salidas/resnet20_w10_20_40_ce_e200_s0.onnx --json salidas/resnet20_w10_20_40_ce_e200_s0.eval.json

# Candidato 3 (Entregado para Bronce)
uv run python entrenar.py resnet20_w10_20_40 --epocas 200 --teacher baseline_resnet56.pth --T 2 --alpha 0.5 --nombre resnet20_w10_20_40_kd_t2a05_e200_s0
uv run python evaluar.py salidas/resnet20_w10_20_40_kd_t2a05_e200_s0.onnx --json salidas/resnet20_w10_20_40_kd_t2a05_e200_s0.eval.json
```

Observaciones:

- El entrenamiento con KD toma ~7h con un CPU
- Para el objetivo de plata conviene explorar otros mecanismos o ir directo por un poco de poder de GPU.
