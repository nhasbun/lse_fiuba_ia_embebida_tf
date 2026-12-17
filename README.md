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

![](./img/pareto.png)

### Nivel Bronce

✅ Alcanzado con modelo resnet20_w10_20_40 + técnica de KD

```
=== bronce.onnx ===
Parámetros:            110,260  (~107.7 KB en int8)
MACs:                  16.05 M
Pico de activaciones:  30.0 KB  (en Conv /features/features.1/c2/c2.0/Conv)
Cuantizando a int8 con esp-ppq y midiendo accuracy en 10000 imágenes de test...
Pesos (.espdl):        148.7 KB  (bronce.espdl)
Accuracy float:        64.13 %
Accuracy int8 (sim):   63.21 %
Niveles que cumple:    Bronce
Compite:               sí
Score:                 0.1422  (menor es mejor)
```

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

### Nivel Plata

✅ Alcanzado con modelo mix_dws_ir_basic_10_18_40 + técnica de KD

```
=== plata.onnx ===
Parámetros:            89,918  (~87.8 KB en int8)
MACs:                  7.25 M
Pico de activaciones:  22.5 KB  (en Conv /features/features.5/f/f.1/f.1.0/Conv)
Cuantizando a int8 con esp-ppq y midiendo accuracy en 10000 imágenes de test...
Pesos (.espdl):        127.7 KB  (plata.espdl)
Accuracy float:        64.04 %
Accuracy int8 (sim):   63.24 %
Niveles que cumple:    Bronce, Plata
Compite:               sí
Score:                 0.0961  (menor es mejor)
```

Camino utilizado:

- Comenzamos a utilizar stages distintos al basic, intentando reducir el uso de recursos. DWS e InvRes ya incluidos como parte del código.
- Inicialmente cambiamos stages por DWS y combinaciones de DWS en stage 1 + stage 2 y basic en stage 3.
- Proponemos algunos modelos. Los mejores resultados comenzaron a verse con redes DWS + IR iniciales.
- Antes de entrenar estimamos el uso de los recursos de la red de forma similar a lo hecho para Bronce. Corremos `prever.py` y luego `evaluar.py` sobre la red no entrenada.

```python
    "mix_dws_dws_basic_10_20_40": {
        "stem": (10, 1),
        "stages": [
            ("dws",   10, 3, 1, 1),
            ("dws",   20, 3, 2, 1),
            ("basic", 40, 3, 2, 1),
        ],
    },

    "mix_dws_basic_basic_10_12_40": {
        "stem": (10, 1),
        "stages": [
            ("dws",   10, 3, 1, 1),
            ("basic", 12, 3, 2, 1),
            ("basic", 40, 3, 2, 1),
        ],
    },

    "mix_dws_ir_basic_10_20_40": {
        "stem": (10, 1),
        "stages": [
            ("dws",   10, 3, 1, 1),
            ("ir",    20, 1, 2, 1),
            ("ir",    20, 2, 1, 2),
            ("basic", 40, 3, 2, 1),
        ],
    },

    "mix_dws_ir_basic_10_18_40": {
        "stem": (10, 1),
        "stages": [
            ("dws",   10, 3, 1, 1),
            ("ir",    18, 1, 2, 1),
            ("ir",    18, 3, 1, 2),
            ("basic", 40, 3, 2, 1),
        ],
    },

    "mix_ir_ir_basic_8_18_36": {
        "stem": (8, 1),
        "stages": [
            ("ir",    8, 4, 1, 1),
            ("ir",   18, 1, 2, 1),
            ("ir",   18, 4, 1, 2),
            ("basic", 36, 3, 2, 1),
        ],
    },

    "mix_dws_dws_basic_8_32_26": {
        "stem": (10, 1),
        "stages": [
            ("dws",   8,  3, 1, 1),
            ("dws",   32, 2, 2, 1),
            ("basic", 26, 2, 1, 1),
        ],
    },
```

- Fue un camino de harta iteración. Nos apoyamos en entrenamiento sobre GPU utilizando la plataforma de https://modal.com/ + KD, similar a la etapa de Bronce.

- El modelo que mejor resultado nos dió fue `mix_dws_ir_basic_10_18_40` -> Pero quedamos justos con un accuracy de 61,93 % cuantizado.

- Acá hicimos un poco de brute force para empujar lo que faltaba. Pasamos el entrenamiento de 300 epochs a 500 epochs, logrando el resultado de Plata.

Reproducción:

```bash
uv run python entrenar.py mix_dws_ir_basic_10_18_40 --epocas 500 --teacher baseline_resnet56.pth --T 2 --alpha 0.5 --nombre mix_dws_ir_basic_10_18_40_kd_t2a05_e500_s0

uv run python evaluar.py salidas/mix_dws_ir_basic_10_18_40_kd_t2a05_e500_s0.onnx --json salidas/mix_dws_ir_basic_10_18_40_kd_t2a05_e500_s0.eval.json
```

Observaciones:

- El monitoreo de recursos previo al entrenamiento fue crucial en esta etapa. Buscamos optimizar al máximo los recursos disponibles y tratar de calzar los parámetros, MACs y activaciones con el techo objetivo.
- El uso de GPU redujo de forma considerable los tiempos de entrenamiento. Pudimos usar KD con
  libertad y epochs también con buen grado de libertad.

### Nivel Oro

✅ Alcanzado con modelo all_dws_8_16_32_48_64 + técnica de KD

```
=== oro.onnx ===
Parámetros:            24,300  (~23.7 KB en int8)
MACs:                  1.86 M
Pico de activaciones:  16.0 KB  (en Conv /features/features.1/f/f.0/f.0.0/Conv)
Cuantizando a int8 con esp-ppq y midiendo accuracy en 10000 imágenes de test...
Pesos (.espdl):        46.9 KB  (oro.espdl)
Accuracy float:        56.39 %
Accuracy int8 (sim):   54.34 %
Niveles que cumple:    Oro
Compite:               no (hay que cumplir la fila de Bronce)
Score:                 0.0321  (menor es mejor)
```

Camino utilizado:

- Iteramos con algunas redes basadas en DWS sin entrenar, dado que son livianas. Optimizamos capas y
  parámetros.
- Nos enfocamos en forma agresiva en reducir y optimizar los recursos.
- Las activaciones, por ejemplo, nos dejan un margen de 0 bytes.

```python
    "all_dws_8_16_32_48_64": {
        "stem": (8, 1),
        "stages": [
            ("dws",  8, 1, 1, 1),
            ("dws", 16, 1, 2, 1),
            ("dws", 32, 2, 1, 1),
            ("dws", 48, 1, 2, 1),
            ("dws", 64, 3, 1, 1),
        ],
    },

    "all_dws_8_16_32_64_80": {
        "stem": (8, 1),
        "stages": [
            ("dws",  8, 1, 1, 1),
            ("dws", 16, 1, 2, 1),
            ("dws", 32, 2, 1, 1),
            ("dws", 64, 1, 2, 1),
            ("dws", 80, 1, 2, 1),
            ("dws", 80, 2, 1, 1),
        ],
    },
```

- Este camino fue un poco más directo que en el caso de Plata.
- Dado que hay poco espacio DWS fue casi obligatorio, luego empezamos a jugar con sus parámetros.
- Luego de optimizados los parámetros y los recursos, hicimos un training de KD + 300 epochs,
  similar a los casos anteriores.

Reproducción:

```bash
uv run python entrenar.py all_dws_8_16_32_48_64 --epocas 300 --teacher baseline_resnet56.pth --T 2 --alpha 0.5 --nombre all_dws_8_16_32_48_64_kd_t2a05_e300_s0

uv run python evaluar.py salidas/all_dws_8_16_32_48_64_kd_t2a05_e300_s0.onnx --json salidas/all_dws_8_16_32_48_64_kd_t2a05_e300_s0.eval.json
```
