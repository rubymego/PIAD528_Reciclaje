"""HT-02: entrena y compara tres modelos con la misma división de datos:
  1. Sequential (CNN pequeña)
  2. Funcional con Input y Model (CNN pequeña)
  3. Funcional con transferencia de aprendizaje: MobileNetV2 (imagenet, congelado)
     + aumento de datos solo en entrenamiento.

Entrada de los tres: 96x96, RGB, valores divididos entre 255 (una sola vez).
MobileNetV2 necesita valores entre -1 y 1: esa conversión (x * 2 - 1) va DENTRO
del modelo como capa Rescaling, así la web y TFLite siguen usando solo /255.
Etiquetas (en este orden): papel, plastico, metal.

Ejecutar desde la carpeta del proyecto:
    .\\.venv\\Scripts\\python.exe entrenar_modelos.py
"""
import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # oculta mensajes informativos de TensorFlow
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # Keras 2 (tf-keras): .h5 compatible con TensorFlow.js
warnings.filterwarnings("ignore")

import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
import tf_keras

VERSION_KERAS = f"tf-keras {tf_keras.__version__} (Keras 2)"

DATOS = Path("datos")
RESULTADOS = Path("resultados")
MODELOS = Path("modelos")
CLASES = ["papel", "plastico", "metal"]
TAMANO = (96, 96)  # (ancho, alto)
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEMILLA = 42
META = 0.85

RESULTADOS.mkdir(exist_ok=True)
MODELOS.mkdir(exist_ok=True)
keras.utils.set_random_seed(SEMILLA)
tf.config.experimental.enable_op_determinism()  # mismos resultados en cada ejecución


def cargar_grupo(grupo):
    """Lee las fotos de datos/<grupo>/<clase> -> RGB, 96x96, /255."""
    imagenes, etiquetas, rutas = [], [], []
    for indice, clase in enumerate(CLASES):
        carpeta = DATOS / grupo / clase
        if not carpeta.exists():
            continue
        for ruta in sorted(carpeta.iterdir()):
            if ruta.suffix.lower() not in EXTENSIONES:
                continue
            bgr = cv2.imread(str(ruta))
            if bgr is None:
                print(f"No se pudo abrir (omitida): {ruta.as_posix()}")
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, TAMANO, interpolation=cv2.INTER_AREA)
            imagenes.append(rgb)
            etiquetas.append(indice)
            rutas.append(ruta.as_posix())
    x = np.array(imagenes, dtype="float32") / 255.0  # única normalización
    y = np.array(etiquetas, dtype="int64")
    return x, y, rutas


def crear_secuencial():
    return keras.Sequential(
        [
            keras.Input(shape=(TAMANO[1], TAMANO[0], 3)),
            layers.Conv2D(16, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Conv2D(32, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(len(CLASES), activation="softmax"),
        ],
        name="secuencial",
    )


def crear_funcional():
    entradas = keras.Input(shape=(TAMANO[1], TAMANO[0], 3), name="imagen")
    x = layers.Conv2D(16, 3, activation="relu", padding="same")(entradas)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.3)(x)
    salidas = layers.Dense(len(CLASES), activation="softmax", name="clase")(x)
    return keras.Model(inputs=entradas, outputs=salidas, name="funcional")


def crear_mobilenet():
    """Transferencia de aprendizaje: MobileNetV2 preentrenado en ImageNet y congelado."""
    entradas = keras.Input(shape=(TAMANO[1], TAMANO[0], 3), name="imagen")
    # La entrada llega en 0..1 (/255); MobileNetV2 espera -1..1
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="escala_mobilenet")(entradas)
    base = keras.applications.MobileNetV2(input_tensor=x, input_shape=(TAMANO[1], TAMANO[0], 3),
                                          include_top=False, weights="imagenet", alpha=1.0)
    base.trainable = False  # congelado: solo se entrena la parte final
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3)(x)
    salidas = layers.Dense(len(CLASES), activation="softmax", name="clase")(x)
    return keras.Model(inputs=entradas, outputs=salidas, name="mobilenetv2")


# Aumento de datos: solo se aplica a las imágenes de entrenamiento (nunca a validación ni prueba)
aumento = keras.Sequential(
    [
        layers.RandomFlip("horizontal", seed=SEMILLA),
        layers.RandomRotation(0.1, seed=SEMILLA + 1),
        layers.RandomZoom(0.15, seed=SEMILLA + 2),
        layers.RandomBrightness(0.2, value_range=(0.0, 1.0), seed=SEMILLA + 3),
        layers.RandomContrast(0.2, seed=SEMILLA + 4),
    ],
    name="aumento_datos",
)


def datos_aumentados(x, y, lote=8):
    ds = tf.data.Dataset.from_tensor_slices((x, y)).shuffle(len(x), seed=SEMILLA)
    # sin num_parallel_calls: el aumento se aplica en orden y el resultado se puede repetir
    ds = ds.batch(lote).map(
        lambda imgs, etqs: (tf.clip_by_value(aumento(imgs, training=True), 0.0, 1.0), etqs))
    return ds


def guardar_curvas(historial, nombre):
    h = historial.history
    fig, ejes = plt.subplots(1, 2, figsize=(10, 3.8))
    for eje, clave, titulo in [(ejes[0], "accuracy", "Exactitud"), (ejes[1], "loss", "Pérdida")]:
        eje.plot(h[clave], label="entrenamiento")
        eje.plot(h["val_" + clave], label="validación")
        eje.set_title(f"{titulo} - {nombre}")
        eje.set_xlabel("época")
        eje.legend()
    fig.tight_layout()
    fig.savefig(RESULTADOS / f"curvas_{nombre}.png", dpi=120)
    plt.close(fig)


def guardar_matriz(cm, nombre, exactitud):
    fig, eje = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay(cm, display_labels=CLASES).plot(ax=eje, cmap="Blues", colorbar=False)
    eje.set_title(f"Matriz de confusión - {nombre}\nexactitud en prueba = {exactitud:.1%}")
    eje.set_xlabel("Predicción")
    eje.set_ylabel("Clase real")
    fig.tight_layout()
    fig.savefig(RESULTADOS / f"matriz_confusion_{nombre}.png", dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ datos
inicio_total = time.perf_counter()
gpus = tf.config.list_physical_devices("GPU")
dispositivo = "GPU" if gpus else "CPU"
print(f"TensorFlow {tf.__version__} | {VERSION_KERAS} | procesador: {dispositivo}")

x_ent, y_ent, _ = cargar_grupo("entrenamiento")
x_pru, y_pru, rutas_pru = cargar_grupo("prueba")
print(f"Entrenamiento: {len(x_ent)} fotos | Prueba: {len(x_pru)} fotos")
for i, c in enumerate(CLASES):
    print(f"  {c:9s} entrenamiento={int((y_ent == i).sum())}  prueba={int((y_pru == i).sum())}")

if len(x_ent) == 0 or len(x_pru) == 0 or len(set(y_ent.tolist())) < len(CLASES):
    raise SystemExit("AVISO: faltan fotos. Coloca fotos de las 3 clases en datos/entrenamiento "
                     "y datos/prueba y vuelve a ejecutar.")
print(f"Forma de entrada: {x_ent.shape[1:]}  rango: {x_ent.min():.2f} a {x_ent.max():.2f}")

# Misma división para los tres modelos: 80 % entrenamiento, 20 % validación
x_tr, x_val, y_tr, y_val = train_test_split(
    x_ent, y_ent, test_size=0.2, stratify=y_ent, random_state=SEMILLA)
print(f"División interna -> entrenamiento: {len(x_tr)} | validación: {len(x_val)}")

# ------------------------------------------------------------------ entrenamiento
filas = []
modelos = {}
CONFIGURACIONES = [
    # (nombre, constructor, usa aumento de datos, descripción de la API)
    ("secuencial", crear_secuencial, False, "Sequential"),
    ("funcional", crear_funcional, False, "Input + Model (funcional)"),
    ("mobilenetv2", crear_mobilenet, True, "Input + Model (funcional) + MobileNetV2 congelado"),
]
for nombre, constructor, usa_aumento, api in CONFIGURACIONES:
    keras.utils.set_random_seed(SEMILLA)
    modelo = constructor()
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    print(f"\n===== Modelo {nombre} =====")
    if nombre == "mobilenetv2":  # el resumen completo tiene más de 150 capas
        print(f"MobileNetV2 congelado + GlobalAveragePooling2D + Dropout(0.3) + Dense(3, softmax) | "
              f"capas: {len(modelo.layers)}")
    else:
        modelo.summary()
    parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                           restore_best_weights=True)
    t0 = time.perf_counter()
    if usa_aumento:
        historial = modelo.fit(datos_aumentados(x_tr, y_tr), validation_data=(x_val, y_val),
                               epochs=40, callbacks=[parada], verbose=2)
    else:
        historial = modelo.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=40,
                               batch_size=8, callbacks=[parada], verbose=2)
    t_ent = time.perf_counter() - t0
    guardar_curvas(historial, nombre)

    _, val_acc = modelo.evaluate(x_val, y_val, verbose=0)
    probs = modelo.predict(x_pru, verbose=0)
    pred = probs.argmax(axis=1)
    exactitud = accuracy_score(y_pru, pred)
    cm = confusion_matrix(y_pru, pred, labels=list(range(len(CLASES))))
    guardar_matriz(cm, nombre, exactitud)
    pd.DataFrame(cm, index=[f"real_{c}" for c in CLASES],
                 columns=[f"pred_{c}" for c in CLASES]).to_csv(
        RESULTADOS / f"matriz_confusion_{nombre}.csv", encoding="utf-8")
    print(f"Exactitud en prueba ({nombre}): {exactitud:.4f}")
    print(classification_report(y_pru, pred, labels=list(range(len(CLASES))),
                                target_names=CLASES, zero_division=0))

    modelos[nombre] = (modelo, probs, pred, cm, exactitud)
    filas.append({
        "modelo": nombre,
        "api": api,
        "aumento_datos": "sí" if usa_aumento else "no",
        "parametros": modelo.count_params(),
        "parametros_entrenables": int(sum(np.prod(v.shape) for v in modelo.trainable_weights)),
        "epocas_entrenadas": len(historial.history["loss"]),
        "exactitud_validacion": round(float(val_acc), 4),
        "exactitud_prueba": round(float(exactitud), 4),
        "aciertos_prueba": int(np.trace(cm)),
        "total_prueba": int(cm.sum()),
        "tiempo_entrenamiento_s": round(t_ent, 2),
    })

# ------------------------------------------------------------------ comparación
comparacion = pd.DataFrame(filas)
comparacion.to_csv(RESULTADOS / "comparacion_modelos.csv", index=False, encoding="utf-8")
print("\nComparación de modelos:")
print(comparacion.to_string(index=False))

fig, eje = plt.subplots(figsize=(8, 4.5))
xpos = np.arange(len(comparacion))
b1 = eje.bar(xpos - 0.2, comparacion["exactitud_validacion"], 0.4, label="validación", color="#2a6f97")
b2 = eje.bar(xpos + 0.2, comparacion["exactitud_prueba"], 0.4, label="prueba", color="#e09f3e")
eje.bar_label(b1, fmt="%.2f", padding=2)
eje.bar_label(b2, fmt="%.2f", padding=2)
eje.axhline(META, color="#b23a48", linestyle="--", label="meta 85 %")
eje.set_xticks(xpos, comparacion["modelo"])
eje.set_ylim(0, 1.15)
eje.set_ylabel("Exactitud")
eje.set_title("Comparación: Sequential vs funcional vs MobileNetV2")
eje.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(RESULTADOS / "comparacion_modelos.png", dpi=120)
plt.close(fig)

# Elegido: mayor exactitud en prueba; si empatan, mayor exactitud en validación.
orden = comparacion.sort_values(["exactitud_prueba", "exactitud_validacion"],
                                ascending=False, kind="stable")
elegido = orden.iloc[0]["modelo"]
modelo, probs, pred, cm, exactitud = modelos[elegido]

# Error más frecuente (fuera de la diagonal)
errores = cm.copy()
np.fill_diagonal(errores, 0)
if errores.sum() == 0:
    texto_error = "No hubo errores en las fotos de prueba."
    mejora = ("Agregar más fotos de prueba con fondos e iluminación distintos para "
              "confirmar que el resultado se mantiene.")
else:
    maximo = errores.max()
    pares = [(r, p) for r, p in zip(*np.nonzero(errores == maximo))]
    descripcion = "; ".join(f"{CLASES[r]} confundido con {CLASES[p]} ({maximo} de {cm[r].sum()})"
                            for r, p in pares)
    texto_error = (f"{descripcion}." if len(pares) == 1 else
                   f"empate entre {len(pares)} confusiones con {maximo} foto(s) cada una: {descripcion}.")
    clases_error = sorted({CLASES[i] for par in pares for i in par}, key=CLASES.index)
    if elegido == "mobilenetv2":
        mejora = (f"Tomar más fotos propias de {', '.join(clases_error)} con distintos fondos, "
                  f"ángulos y luz (ya se usa aumento de datos), y con más datos hacer ajuste fino: "
                  f"descongelar las últimas capas de MobileNetV2 con una tasa de aprendizaje baja.")
    else:
        mejora = (f"Tomar más fotos de {', '.join(clases_error)} con distintos fondos, ángulos "
                  f"y luz, y aplicar aumento de datos (volteo, rotación y brillo) solo al "
                  f"conjunto de entrenamiento.")

# Predicción por foto de prueba del modelo elegido
pd.DataFrame({
    "archivo": rutas_pru,
    "clase_real": [CLASES[i] for i in y_pru],
    "prediccion": [CLASES[i] for i in pred],
    "puntuacion": probs.max(axis=1).round(4),
    "correcto": pred == y_pru,
}).to_csv(RESULTADOS / "predicciones_prueba.csv", index=False, encoding="utf-8")

modelo.save("modelos/modelo.h5")

duracion = time.perf_counter() - inicio_total
resumen = (
    f"TensorFlow {tf.__version__} | {VERSION_KERAS} | procesador: {dispositivo}\n"
    f"Fotos: entrenamiento={len(x_ent)} (ajuste={len(x_tr)}, validación={len(x_val)}), "
    f"prueba={len(x_pru)}\n"
    f"Entrada: 96x96 RGB /255 | etiquetas: {', '.join(CLASES)}\n"
    f"Modelo elegido: {elegido}\n"
    f"Exactitud en prueba: {exactitud:.2%} (meta 85 %: "
    f"{'cumplida' if exactitud >= META else 'no cumplida'})\n"
    f"Error más frecuente: {texto_error}\n"
    f"Mejora concreta: {mejora}\n"
    f"Modelo guardado en modelos/modelo.h5\n"
    f"Tiempo total: {duracion:.1f} s\n"
)
print("\n" + resumen)
(RESULTADOS / "resumen_evaluacion.txt").write_text(resumen, encoding="utf-8")
