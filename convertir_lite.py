"""HT-04: convierte modelos/modelo.h5 a modelos/modelo.tflite (sin cuantización).

Ejecutar desde la carpeta del proyecto:
    .\\.venv\\Scripts\\python.exe convertir_lite.py
"""
import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # oculta mensajes informativos de TensorFlow
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # Keras 2 (tf-keras): .h5 compatible con TensorFlow.js
warnings.filterwarnings("ignore")

from pathlib import Path

import tensorflow as tf

ORIGEN = Path("modelos/modelo.h5")
DESTINO = Path("modelos/modelo.tflite")

if not ORIGEN.exists():
    raise SystemExit(f"No existe {ORIGEN.as_posix()}. Ejecuta primero entrenar_modelos.py")

modelo = tf.keras.models.load_model(ORIGEN, compile=False)
convertidor = tf.lite.TFLiteConverter.from_keras_model(modelo)  # sin optimizaciones
contenido = convertidor.convert()
DESTINO.write_bytes(contenido)

print(f"TensorFlow {tf.__version__}")
print(f"Modelo convertido: {DESTINO.as_posix()}")
print(f"Tamaño .h5: {ORIGEN.stat().st_size / 1024:.1f} KB | "
      f"tamaño .tflite: {DESTINO.stat().st_size / 1024:.1f} KB")
