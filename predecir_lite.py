"""HT-04: clasifica una foto con modelos/modelo.tflite.

Uso (desde la carpeta del proyecto):
    .\\.venv\\Scripts\\python.exe predecir_lite.py datos/prueba/metal/lata_01.jpg
"""
import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # oculta mensajes informativos de TensorFlow
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
warnings.filterwarnings("ignore")

import sys
import time
from pathlib import Path

import cv2
import numpy as np

MODELO = Path("modelos/modelo.tflite")
CLASES = ["papel", "plastico", "metal"]  # mismo orden que en el entrenamiento
TAMANO = (96, 96)

if len(sys.argv) != 2:
    print("Uso: .\\.venv\\Scripts\\python.exe predecir_lite.py <ruta_de_la_imagen>")
    sys.exit(1)

ruta = sys.argv[1]
bgr = cv2.imread(ruta)
if bgr is None:
    print(f"Error: no se pudo leer la imagen '{ruta}'. "
          "Revisa que la ruta exista y que sea una imagen válida.")
    sys.exit(1)

if not MODELO.exists():
    print(f"Error: no existe {MODELO.as_posix()}. Ejecuta primero convertir_lite.py")
    sys.exit(1)

import tensorflow as tf  # se importa después de validar la imagen (tarda unos segundos)

# Mismo preprocesamiento que en el entrenamiento: RGB, 96x96, /255
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
rgb = cv2.resize(rgb, TAMANO, interpolation=cv2.INTER_AREA)
entrada = np.expand_dims(rgb.astype("float32") / 255.0, axis=0)  # (1, 96, 96, 3)

interprete = tf.lite.Interpreter(model_path=str(MODELO))
interprete.allocate_tensors()
detalles_entrada = interprete.get_input_details()
detalles_salida = interprete.get_output_details()

interprete.set_tensor(detalles_entrada[0]["index"], entrada)
inicio = time.perf_counter()
interprete.invoke()
ms = (time.perf_counter() - inicio) * 1000
probabilidades = interprete.get_tensor(detalles_salida[0]["index"])[0]

indice = int(np.argmax(probabilidades))
print(f"Imagen: {Path(ruta).as_posix()}")
print(f"Predicción: {CLASES[indice]} (puntuación {probabilidades[indice]:.4f})")
print("Probabilidades: " + ", ".join(
    f"{c}={p:.4f}" for c, p in zip(CLASES, probabilidades)))
print(f"Tiempo de invoke(): {ms:.2f} ms")
