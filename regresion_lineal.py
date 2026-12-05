"""HT-02: regresión lineal peso_g ~ cantidad_hojas.

Usa datos/hojas_peso.csv. Las líneas que empiezan con # son comentarios; la
primera se usa como nota de origen de los datos (por ejemplo, "Peso calculado con
ficha técnica (80 g/m²)") y aparece en el título de la gráfica.
Si no existe, usa datos/hojas_peso_EJEMPLO.csv y lo avisa.

Ejecutar desde la carpeta del proyecto:
    .\\.venv\\Scripts\\python.exe regresion_lineal.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

REAL = Path("datos/hojas_peso.csv")
EJEMPLO = Path("datos/hojas_peso_EJEMPLO.csv")
RESULTADOS = Path("resultados")
RESULTADOS.mkdir(exist_ok=True)

if REAL.exists():
    archivo, es_ejemplo = REAL, False
else:
    archivo, es_ejemplo = EJEMPLO, True
    print("AVISO: no existe datos/hojas_peso.csv; se usan DATOS DE EJEMPLO "
          f"({EJEMPLO.as_posix()}). Reemplázalos por tus mediciones.")

# Nota de origen: primera línea de comentario del CSV (texto antes de ":")
nota = ""
primera = archivo.read_text(encoding="utf-8").splitlines()[0]
if primera.startswith("#"):
    nota = primera.lstrip("# ").split(":")[0].strip()

datos = pd.read_csv(archivo, comment="#")
print(f"Archivo: {archivo.as_posix()} | filas: {len(datos)}")
if nota:
    print(f"Origen de los datos: {nota}")
print(datos.head().to_string(index=False))

x = datos[["cantidad_hojas"]]
y = datos["peso_g"]
x_ent, x_pru, y_ent, y_pru = train_test_split(x, y, test_size=0.25, random_state=42)

modelo = LinearRegression().fit(x_ent, y_ent)
y_pred = modelo.predict(x_pru)

mse = mean_squared_error(y_pru, y_pred)
rmse = float(np.sqrt(mse))
r2 = r2_score(y_pru, y_pred)

resumen = (
    f"Archivo: {archivo.as_posix()}{'  (DATOS DE EJEMPLO, reemplazar)' if es_ejemplo else ''}\n"
    + (f"Origen de los datos: {nota}\n" if nota else "")
    + f"Filas: {len(datos)} | entrenamiento: {len(x_ent)} | prueba: {len(x_pru)}\n"
    f"Hojas en prueba: {sorted(x_pru['cantidad_hojas'].tolist())}\n"
    f"Ecuación: peso_g = {modelo.coef_[0]:.4f} * cantidad_hojas + {modelo.intercept_:.4f}\n"
    f"MSE (prueba): {mse:.6f}\n"
    f"RMSE (prueba): {rmse:.6f} g\n"
    f"R² (prueba): {r2:.6f}\n"
)
print("\n" + resumen)
(RESULTADOS / "regresion_metricas.txt").write_text(resumen, encoding="utf-8")

fig, eje = plt.subplots(figsize=(6.5, 4.5))
eje.scatter(x_ent, y_ent, label="entrenamiento", color="#2a6f97")
eje.scatter(x_pru, y_pru, label="prueba", color="#e09f3e", marker="s")
rango = np.linspace(x["cantidad_hojas"].min(), x["cantidad_hojas"].max(), 100)
eje.plot(rango, modelo.predict(pd.DataFrame({"cantidad_hojas": rango})),
         color="#b23a48", label="recta ajustada")
eje.set_xlabel("cantidad_hojas")
eje.set_ylabel("peso_g")
titulo = f"Regresión lineal (R² prueba = {r2:.3f}, RMSE = {rmse:.2f} g)"
if es_ejemplo:
    titulo += "\nDATOS DE EJEMPLO"
elif nota:
    titulo += f"\n{nota}"
eje.set_title(titulo)
eje.legend()
eje.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULTADOS / "regresion_lineal.png", dpi=120)
plt.close(fig)
print("Gráfica guardada en resultados/regresion_lineal.png")
