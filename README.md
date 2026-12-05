# PIAD-528 · Clasificador de reciclaje (papel, plástico y metal)

Trabajo integrador del Taller de Machine Learning (SENATI). Clasificador de imágenes
entrenado con fotos propias, publicado en una página web con TensorFlow.js y probado
localmente con OpenCV y TensorFlow Lite.

Autora: Saira Ruby Mego Burgos

## Datos del modelo

| Dato | Valor |
|---|---|
| Tamaño de entrada | 96 x 96 píxeles |
| Color | RGB (OpenCV lee en BGR y se convierte a RGB) |
| Escala | valores divididos entre 255 (una sola vez) |
| Forma del tensor | `[1, 96, 96, 3]` |
| Etiquetas, en orden | `0 = papel`, `1 = plastico`, `2 = metal` |
| Modelo elegido | MobileNetV2 (ImageNet, congelado) + GlobalAveragePooling2D + Dropout + Dense(3, softmax) |

El modelo MobileNetV2 trae dentro una capa `Rescaling(2, -1)` que pasa la entrada de 0..1 a
-1..1 (lo que pide MobileNetV2). Por eso, fuera del modelo (Python, web y TFLite) el
preprocesamiento es siempre el mismo: RGB, 96x96 y /255.

## Versiones usadas

| Herramienta | Versión |
|---|---|
| Windows | 11 Pro |
| Python | 3.10.11 |
| TensorFlow | 2.22.0 (solo CPU) |
| tf-keras (Keras 2, usado para entrenar) | 2.22.0 |
| NumPy | 2.2.6 |
| Pandas | 2.3.3 |
| Matplotlib | 3.10.9 |
| OpenCV (opencv-python) | 5.1.0.95 |
| scikit-learn | 1.7.2 |
| tensorflowjs (convertidor, en `.venv_tfjs`) | 4.22.0 |
| TensorFlow.js en el navegador (CDN) | 4.22.0 |

La lista completa está en `requirements.txt` (entrenamiento) y `requirements_tfjs.txt`
(convertidor).

## Estructura

```
PIAD528_Reciclaje/
  datos/entrenamiento/papel, plastico, metal   (15 fotos por clase)
  datos/prueba/papel, plastico, metal          (5 fotos por clase)
  datos/hojas_peso.csv                         (mediciones para la regresión)
  modelos/        modelo.h5, modelo.tflite
  resultados/     inventario, gráficos, matrices de confusión, métricas
  web/            index.html, estilos.css, app.js, modelo/ (model.json + .bin)
  preparar_datos.py, entrenar_modelos.py, regresion_lineal.py,
  convertir_lite.py, predecir_lite.py
```

## Orden de ejecución (terminal PowerShell de VS Code, en la carpeta del proyecto)

### 1. Entorno de entrenamiento

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

(La primera vez se instaló con
`.\.venv\Scripts\python.exe -m pip install tensorflow pandas numpy matplotlib opencv-python scikit-learn tf-keras`
y luego `.\.venv\Scripts\python.exe -m pip freeze > requirements.txt`.)

### 2. HT-01 · Preparación de datos

```powershell
.\.venv\Scripts\python.exe preparar_datos.py
```

Genera `resultados/inventario.csv`, `resultados/conteo_por_clase.csv`,
`resultados/distribucion.png` y `resultados/tiempo_preparacion.txt` (procesador y tiempo).

### 3. HT-02 · Entrenamiento y regresión

```powershell
.\.venv\Scripts\python.exe entrenar_modelos.py
.\.venv\Scripts\python.exe regresion_lineal.py
```

- `entrenar_modelos.py` entrena tres modelos con la misma división (80 % ajuste / 20 %
  validación, semilla 42): un `Sequential`, uno con la API funcional (`Input` + `Model`) y uno
  funcional con transferencia de aprendizaje (MobileNetV2 preentrenado en ImageNet, congelado,
  con aumento de datos solo en entrenamiento). Los evalúa con `datos/prueba` y guarda el mejor
  en `modelos/modelo.h5` (mayor exactitud en prueba; si empatan, mayor exactitud en validación).
  La primera vez descarga los pesos de MobileNetV2 (unos 9 MB) en `~/.keras/models`.
  El resultado se repite en cada ejecución (semillas fijas y operaciones deterministas).
  Resultados: `comparacion_modelos.csv/.png`, `matriz_confusion_*.png/.csv`,
  `curvas_*.png`, `predicciones_prueba.csv` y `resumen_evaluacion.txt`.
- `regresion_lineal.py` usa `datos/hojas_peso.csv` (columnas `cantidad_hojas`, `peso_g`).
  Si no existe, usa `datos/hojas_peso_EJEMPLO.csv` y lo avisa. Guarda
  `resultados/regresion_lineal.png` y `resultados/regresion_metricas.txt` (MSE, RMSE, R²).

### 4. HT-03 · Conversión a TensorFlow.js y página web

El convertidor se instala en un entorno aparte para no cambiar las bibliotecas de entrenamiento:

```powershell
py -3.10 -m venv .venv_tfjs
.\.venv_tfjs\Scripts\python.exe -m pip install --no-deps -r requirements_tfjs.txt
New-Item -ItemType Directory -Force .venv_tfjs\Lib\site-packages\tensorflow_decision_forests
Set-Content .venv_tfjs\Lib\site-packages\tensorflow_decision_forests\__init__.py "# modulo vacio"
.\.venv_tfjs\Scripts\tensorflowjs_converter --input_format=keras modelos/modelo.h5 web/modelo
dir web\modelo
```

`web/modelo` debe tener `model.json` y los pesos en `group1-shard1of3.bin`,
`group1-shard2of3.bin` y `group1-shard3of3.bin`.

Notas de compatibilidad:
- `tensorflowjs` 4.22 depende de `tensorflow-decision-forests`, que no existe para Windows,
  por eso se instala con `--no-deps` y se crea un módulo vacío con ese nombre (solo se usa
  para modelos de bosques de decisión, no para modelos Keras).
- Los scripts activan `TF_USE_LEGACY_KERAS=1` (Keras 2 / tf-keras). Con Keras 3 el `.h5`
  se convierte, pero TensorFlow.js 4.22 no lo carga
  (“An InputLayer should be passed either a batchInputShape or an inputShape”).

Servidor local:

```powershell
.\.venv\Scripts\python.exe -m http.server 8000 --directory web
```

Abrir http://localhost:8000/ en el navegador, elegir una foto y ver la predicción.
Para detener el servidor: `Ctrl + C`.

### 5. HT-04 · TensorFlow Lite

```powershell
.\.venv\Scripts\python.exe convertir_lite.py
.\.venv\Scripts\python.exe predecir_lite.py datos/prueba/papel/<foto>.jpg
.\.venv\Scripts\python.exe predecir_lite.py datos/prueba/plastico/<foto>.jpg
.\.venv\Scripts\python.exe predecir_lite.py datos/prueba/metal/<foto>.jpg
.\.venv\Scripts\python.exe predecir_lite.py datos/prueba/metal/no_existe.jpg
```

`predecir_lite.py` muestra la clase, la puntuación, las tres probabilidades y el tiempo de
`invoke()` en milisegundos. Con una ruta inexistente muestra un mensaje claro y termina.

## Privacidad

Las fotos son de residuos (papel, plástico y metal). Antes de publicarlas se revisa que no
aparezcan rostros, documentos ni datos personales.
