"""HT-01: inventario de las fotos propias (papel, plastico, metal).

Ejecutar desde la carpeta del proyecto:
    .\\.venv\\Scripts\\python.exe preparar_datos.py
"""
import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # oculta mensajes informativos de TensorFlow
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
warnings.filterwarnings("ignore")

import platform
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

inicio = time.perf_counter()

DATOS = Path("datos")
RESULTADOS = Path("resultados")
GRUPOS = ["entrenamiento", "prueba"]
CLASES = ["papel", "plastico", "metal"]
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

RESULTADOS.mkdir(exist_ok=True)

# ---------------------------------------------------------------- recorrido
registros = []
omitidas = []
ejemplo_mostrado = False

for grupo in GRUPOS:
    for clase in CLASES:
        carpeta = DATOS / grupo / clase
        carpeta.mkdir(parents=True, exist_ok=True)
        for ruta in sorted(carpeta.iterdir()):
            if not ruta.is_file() or ruta.suffix.lower() not in EXTENSIONES:
                continue
            imagen = cv2.imread(str(ruta))
            if imagen is None:
                print(f"No se pudo abrir (omitida): {ruta.as_posix()}")
                omitidas.append(ruta.as_posix())
                continue
            alto, ancho = imagen.shape[:2]
            if not ejemplo_mostrado:
                arreglo = np.asarray(imagen)
                print(f"Ejemplo: {ruta.as_posix()}")
                print(f"  image.shape = {arreglo.shape}  (alto, ancho, canales BGR)")
                print(f"  dtype = {arreglo.dtype}, min = {arreglo.min()}, max = {arreglo.max()}")
                ejemplo_mostrado = True
            registros.append(
                {
                    "ruta": ruta.as_posix(),
                    "clase": clase,
                    "grupo": grupo,
                    "ancho": ancho,
                    "alto": alto,
                }
            )

inventario = pd.DataFrame(registros, columns=["ruta", "clase", "grupo", "ancho", "alto"])
inventario.to_csv(RESULTADOS / "inventario.csv", index=False, encoding="utf-8")
print(f"\nInventario guardado en {(RESULTADOS / 'inventario.csv').as_posix()}")
print(f"Fotos válidas: {len(inventario)} | omitidas: {len(omitidas)}")

# ---------------------------------------------------------------- conteo
conteo = (
    inventario.groupby(["grupo", "clase"]).size()
    .unstack(fill_value=0)
    .reindex(index=GRUPOS, columns=CLASES, fill_value=0)
)
conteo["total"] = conteo.sum(axis=1)
conteo.loc["total"] = conteo.sum()
print("\nFotos válidas por grupo y clase:")
print(conteo.to_string())
conteo.to_csv(RESULTADOS / "conteo_por_clase.csv", encoding="utf-8")

if len(inventario):
    print("\nTamaños (píxeles):")
    print(inventario[["ancho", "alto"]].describe().loc[["min", "mean", "max"]].round(1).to_string())

# ---------------------------------------------------------------- gráfico
fig, ax = plt.subplots(figsize=(7, 4.5))
x = np.arange(len(CLASES))
ancho_barra = 0.38
colores = {"entrenamiento": "#2a6f97", "prueba": "#e09f3e"}
for i, grupo in enumerate(GRUPOS):
    valores = conteo.loc[grupo, CLASES].values
    barras = ax.bar(x + (i - 0.5) * ancho_barra, valores, ancho_barra,
                    label=grupo, color=colores[grupo])
    ax.bar_label(barras, padding=2)
ax.set_xticks(x, CLASES)
ax.set_ylabel("Fotos válidas")
ax.set_title("Distribución de fotos por clase y grupo")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULTADOS / "distribucion.png", dpi=120)
plt.close(fig)
print(f"\nGráfico guardado en {(RESULTADOS / 'distribucion.png').as_posix()}")

# ---------------------------------------------------------------- procesador y tiempo
duracion_proceso = time.perf_counter() - inicio  # lectura + conteo + gráfico
try:
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    dispositivo = f"GPU ({', '.join(g.name for g in gpus)})" if gpus else "CPU"
except Exception:  # TensorFlow no es necesario para este paso
    dispositivo = "CPU (OpenCV/NumPy/Pandas no usan GPU)"

procesador = platform.processor() or platform.machine()
duracion = time.perf_counter() - inicio
resumen = (
    f"Procesador usado: {dispositivo}\n"
    f"Detalle del procesador: {procesador}\n"
    f"Sistema: {platform.system()} {platform.version()} | Python {platform.python_version()}\n"
    f"Fotos válidas: {len(inventario)} | omitidas: {len(omitidas)}\n"
    f"Tiempo de lectura, conteo y gráfico: {duracion_proceso:.2f} s\n"
    f"Tiempo de ejecución total (incluye detectar CPU/GPU con TensorFlow): {duracion:.2f} s\n"
)
if omitidas:
    resumen += "Omitidas:\n" + "\n".join(f"  {r}" for r in omitidas) + "\n"
print("\n" + resumen)
(RESULTADOS / "tiempo_preparacion.txt").write_text(resumen, encoding="utf-8")

if len(inventario) == 0:
    print("AVISO: no hay fotos todavía. Coloca tus fotos en datos/entrenamiento/<clase> "
          "y datos/prueba/<clase> y vuelve a ejecutar este script.")
