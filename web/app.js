// Clasificador de reciclaje con TensorFlow.js
// Entrada: 96x96, RGB, valores /255. Etiquetas en el mismo orden del entrenamiento.
const ETIQUETAS = ["papel", "plastico", "metal"];
const TAMANO = 96;

const estado = document.getElementById("estado");
const selector = document.getElementById("selector");
const vistaPrevia = document.getElementById("vistaPrevia");
const sinFoto = document.getElementById("sinFoto");
const prediccion = document.getElementById("prediccion");
const listaProbabilidades = document.getElementById("probabilidades");

let modelo = null;
let urlAnterior = null;

async function cargarModelo() {
  try {
    modelo = await tf.loadLayersModel("modelo/model.json");
    estado.textContent = `Modelo cargado (TensorFlow.js ${tf.version.tfjs}, backend ${tf.getBackend()}). Elige una foto.`;
    selector.disabled = false;
  } catch (error) {
    estado.textContent = "No se pudo cargar modelo/model.json. Abre la página con el servidor local (http://localhost:8000/).";
    estado.classList.add("error");
    console.error(error);
  }
}

// Pone la foto en la vista previa y espera a que termine de cargar
function cargarVistaPrevia(img, url) {
  return new Promise((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error("No se pudo leer la imagen"));
    img.src = url;
  });
}

async function clasificar(img) {
  // Redimensiona a 96x96 en un canvas
  const lienzo = document.createElement("canvas");
  lienzo.width = TAMANO;
  lienzo.height = TAMANO;
  const ctx = lienzo.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, TAMANO, TAMANO);

  const salida = tf.tidy(() => {
    const tensor = tf.browser.fromPixels(lienzo, 3) // 3 canales = RGB (sin alfa)
      .toFloat()
      .div(255)          // misma escala que en el entrenamiento
      .expandDims(0);    // dimensión de lote: [1, 96, 96, 3]
    return modelo.predict(tensor);
  });
  const probabilidades = Array.from(await salida.data());
  salida.dispose();
  return probabilidades;
}

function mostrarResultado(probabilidades) {
  const indice = probabilidades.indexOf(Math.max(...probabilidades));
  prediccion.textContent = `Resultado: ${ETIQUETAS[indice]} (${(probabilidades[indice] * 100).toFixed(1)} %)`;
  listaProbabilidades.innerHTML = "";
  ETIQUETAS.forEach((etiqueta, i) => {
    const porcentaje = (probabilidades[i] * 100).toFixed(1);
    const li = document.createElement("li");
    li.innerHTML = `${etiqueta}: ${porcentaje} %<div class="barra"><span style="width:${porcentaje}%"></span></div>`;
    listaProbabilidades.appendChild(li);
  });
}

selector.addEventListener("change", async () => {
  const archivo = selector.files[0];
  if (!archivo || !modelo) return;

  if (urlAnterior) URL.revokeObjectURL(urlAnterior);
  urlAnterior = URL.createObjectURL(archivo);

  prediccion.textContent = "Clasificando...";
  listaProbabilidades.innerHTML = "";
  vistaPrevia.hidden = false;
  sinFoto.hidden = true;

  try {
    await cargarVistaPrevia(vistaPrevia, urlAnterior);
    const probabilidades = await clasificar(vistaPrevia);
    mostrarResultado(probabilidades);
    console.log(archivo.name, probabilidades);
  } catch (error) {
    prediccion.textContent = "No se pudo clasificar la imagen.";
    console.error(error);
  }
  selector.value = ""; // permite volver a elegir la misma foto
});

cargarModelo();
