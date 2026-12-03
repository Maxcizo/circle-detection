# Tecnologías utilizadas y justificación

Este documento explica, en lenguaje sencillo, **qué se usa** en el contador de tapas, **para qué sirve** cada cosa y **por qué se eligió** frente a otras opciones.

---

## 1. Visión general

El problema a resolver es: *contar cuántas tapas salen de una máquina a partir de un video.*

La solución sigue la misma lógica que usaría una persona mirando la máquina:

1. **Mantener la vista fija** en el mismo lugar aunque la cámara se mueva un poco.
2. **Mirar solo la salida** de la máquina e ignorar el resto.
3. **Reconocer las tapas** por su color azul.
4. **No perder de vista** cada tapa mientras avanza.
5. **Contarla una vez** cuando pasa por un punto concreto.

Cada uno de esos pasos se implementa con una técnica de visión artificial, descrita abajo.

---

## 2. Herramientas de software

### Python
**Qué es:** un lenguaje de programación de propósito general, muy usado en ciencia de datos, inteligencia artificial y visión por computadora.

**Por qué se eligió:**
- Es el lenguaje estándar para prototipos de visión artificial: casi toda la documentación y los ejemplos de OpenCV están en Python.
- El código es corto y legible; todo el sistema cabe en un solo archivo de unas 500 líneas (la mitad son comentarios y documentación).
- Las partes pesadas (procesar imágenes) no se ejecutan en Python puro, sino en OpenCV y NumPy, que están escritos en C/C++. Así se tiene la facilidad de Python con la velocidad de C++.

### OpenCV (`cv2`)
**Qué es:** la biblioteca de visión por computadora de código abierto más usada del mundo. Incluye cientos de funciones para leer video, transformar imágenes, detectar formas, etc.

**Para qué se usa aquí:** prácticamente todo el procesamiento de imagen:
- Leer el video o la cámara (`VideoCapture`) y guardar el resultado (`VideoWriter`).
- Convertir colores (BGR → HSV) y filtrar el azul (`inRange`).
- Limpiar la imagen (operaciones morfológicas) y encontrar contornos.
- Detectar puntos característicos (ORB) y calcular la homografía para estabilizar.
- Agrupar píxeles con k-means.
- Dibujar los resultados y mostrar la ventana interactiva.

**Por qué se eligió:**
- Es gratuita, madura y está optimizada para correr en tiempo real en una CPU normal.
- Tiene en una sola biblioteca todo lo que el proyecto necesita; no hace falta combinar varias.
- Funciona igual en Windows, macOS y Linux.

### NumPy
**Qué es:** la biblioteca base de Python para trabajar con arreglos (vectores y matrices) de forma rápida.

**Para qué se usa aquí:**
- En OpenCV para Python, cada imagen **es** un arreglo de NumPy, así que se usa de forma natural.
- Operaciones geométricas: multiplicar matrices de transformación, calcular distancias, vectores normales y productos punto para saber de qué lado de la línea está una tapa.

**Por qué se eligió:** es el estándar de facto y es la "moneda común" con OpenCV. No hay alternativa razonable.

### Biblioteca estándar de Python
Módulos que vienen incluidos con Python, sin instalar nada:

| Módulo | Uso en el proyecto |
|---|---|
| `argparse` | Leer las opciones de la línea de comandos (`--video`, `--csv`, etc.). |
| `csv` | Exportar el registro de conteos a un archivo que se abre en Excel. |
| `json` | Guardar y cargar la máscara marcada con el mouse. |
| `collections.deque` | Guardar las últimas 40 posiciones de cada tapa (su "rastro") con tamaño limitado. |
| `os`, `time` | Manejo de rutas de archivo y medición de tiempo / velocidad de procesamiento. |

**Justificación:** usar la biblioteca estándar evita dependencias extra; el proyecto solo necesita instalar OpenCV y NumPy.

### Entornos: pip / conda
Se incluyen `requirements.txt` (para `pip`) y `environment.yml` (para `conda`). Ambos sirven para que cualquiera instale exactamente lo necesario con un solo comando, sin afectar otros proyectos de su computadora.

### Git y GitHub
**Git** guarda el historial de cambios del código; **GitHub** lo aloja en línea para compartirlo, respaldarlo y colaborar.

---

## 3. Técnicas de visión artificial

### 3.1 Estabilización de video: ORB + homografía + RANSAC

**El problema:** en el video la cámara se mueve ligeramente (está en mano o vibra). Si la zona de conteo estuviera fija en la pantalla, se "resbalaría" fuera de la salida de la máquina.

**La solución, paso a paso:**
1. **ORB** (*Oriented FAST and Rotated BRIEF*) busca en la imagen cientos de "puntos característicos": esquinas y detalles fáciles de reconocer (tornillos, bordes de la máquina, etc.).
2. Se buscan los mismos puntos en el cuadro actual y en el primer cuadro, y se **emparejan**.
3. Con esos pares se calcula una **homografía**: una matriz de 3×3 que describe cómo "deformar" el cuadro actual para que encaje exactamente sobre el primero (desplazamiento, giro, zoom y perspectiva).
4. **RANSAC** descarta los emparejamientos erróneos (por ejemplo, puntos sobre las tapas, que sí se mueven) y calcula la homografía solo con los puntos confiables del fondo.

**Por qué esta técnica:**
- ORB es **libre de patentes y muy rápido**, a diferencia de SIFT o SURF, que son más lentos (y SURF tiene restricciones de licencia).
- La homografía corrige también los cambios de perspectiva, no solo los desplazamientos.
- Para ganar velocidad, los puntos se buscan en una imagen reducida a la mitad (~4 veces más rápido) y el resultado se reescala.
- Si en algún cuadro la estimación falla, se reutiliza la última homografía válida, para que la imagen no "salte".
- Puede desactivarse con `--sin-estabilizar` cuando la cámara está fija.

### 3.2 Región de interés (máscara / ROI)

**Qué es:** un polígono de 4 esquinas que delimita la salida de la máquina. Todo lo que está fuera se ignora.

**Por qué:**
- **Precisión:** en el video hay muchas tapas azules sobre la banda transportadora que **no** deben contarse todavía. La máscara asegura que solo se analice el punto de salida.
- **Velocidad:** solo se procesa el rectángulo que encierra la máscara, una fracción pequeña del cuadro.
- **Flexibilidad:** la máscara se puede marcar con el mouse (`--elegir-mascara`) y se guarda en un archivo JSON para no repetirlo.

### 3.3 Detección por color en el espacio HSV

**Qué es:** las imágenes normalmente se representan en **BGR** (cantidad de azul, verde y rojo de cada píxel). El espacio **HSV** las representa como:
- **H (tono):** qué color es (azul, rojo, verde…).
- **S (saturación):** qué tan intenso es el color.
- **V (valor):** qué tan claro u oscuro es.

**Por qué HSV:** una tapa azul en sombra y una en plena luz tienen valores BGR muy distintos, pero su **tono** es prácticamente el mismo. Filtrar por tono hace la detección mucho más robusta a cambios de iluminación. Con un solo rango (`AZUL_MIN` a `AZUL_MAX`) se aíslan todas las tapas.

### 3.4 Limpieza morfológica

Después del filtro de color quedan imperfecciones: puntitos sueltos (ruido) y huecos dentro de las tapas (brillos o reflejos).

- **Apertura** (*opening*): elimina los puntos pequeños sueltos.
- **Cierre** (*closing*): rellena los huecos dentro de cada tapa.

**Por qué:** son operaciones muy rápidas que dejan cada tapa como una mancha sólida y limpia, lo que facilita contarlas.

### 3.5 Contornos, área y centroide

- Se buscan los **contornos** (el borde de cada mancha azul).
- Se descartan las manchas demasiado pequeñas (`AREA_MIN`): ruido o tapas cortadas en el borde.
- El **centro** de cada tapa se calcula con los **momentos de imagen** (el "centro de masa" de la mancha).

### 3.6 Separación de tapas pegadas con k-means

**El problema:** a veces dos o más tapas salen juntas y forman una sola mancha.

**La solución:**
1. Se estima cuántas tapas hay dividiendo el área de la mancha entre el área típica de una tapa (`AREA_TAPA`).
2. Si son varias, se usa **k-means**, un algoritmo que divide los píxeles de la mancha en *n* grupos; el centro de cada grupo es una tapa.

**Por qué:** es simple, rápido y no requiere entrenamiento. Funciona bien porque las tapas tienen un tamaño casi constante.

### 3.7 Seguimiento de objetos (tracking)

**El problema:** detectar tapas en cada cuadro no basta; hay que saber que la tapa del cuadro 101 es **la misma** que la del cuadro 100, para no contarla dos veces.

**La solución:**
- Cada tapa nueva recibe un **ID**.
- Se **predice** dónde estará en el siguiente cuadro usando su posición y velocidad.
- Cada detección se asocia con la tapa cuya predicción esté más cerca (empezando por los pares más cercanos), siempre que no supere `DIST_MAX`.
- La velocidad se **suaviza** (70 % la anterior, 30 % la nueva) para tolerar pequeños errores.
- Si una tapa deja de verse unos cuadros (un reflejo, una oclusión), se **recuerda** hasta `MAX_PERDIDO` cuadros por si reaparece.

**Por qué esta técnica y no un rastreador más complejo (SORT, DeepSORT, filtros de Kalman):** las tapas se mueven despacio, en una zona pequeña y con trayectorias predecibles. Un rastreador por proximidad con predicción de velocidad resuelve el problema con unas 40 líneas de código, sin dependencias adicionales y sin costo de cómputo apreciable.

### 3.8 Conteo por cruce de línea con histéresis

**Cómo funciona:**
- La línea de conteo atraviesa la máscara (a la mitad, configurable con `POS_LINEA`).
- Para cada tapa se calcula su **distancia con signo** a la línea: negativa del lado de entrada, positiva del lado de salida.
- Una tapa se cuenta cuando pasa de **entrada → salida**, y se marca como contada para no repetirla.

**Histéresis (`MARGEN`):** alrededor de la línea hay una franja de tolerancia de unos píxeles. Una tapa debe salir claramente de esa franja para cambiar de lado. Así se evitan conteos falsos cuando una tapa "tiembla" justo encima de la línea.

**Por qué cruce de línea y no contar detecciones:** contar las tapas visibles en cada cuadro daría números repetidos. El cruce de línea es el método estándar en conteo industrial (personas, vehículos, productos) porque cada objeto cruza una sola vez.

### 3.9 Escalado automático de parámetros

Los tamaños (área de una tapa, distancia máxima por cuadro, margen) se calibraron con una máscara de referencia. Al iniciar, el programa compara el tamaño de la máscara actual con la de referencia y **reescala** esos valores automáticamente.

**Por qué:** el mismo programa funciona con videos de otra resolución o con la cámara más cerca o más lejos, sin tener que recalibrar a mano.

---

## 4. ¿Por qué no se usó…?

### …detección de círculos (transformada de Hough)?
Es la primera idea para objetos redondos, pero aquí presenta problemas:
- Vistas en perspectiva, las tapas parecen **elipses**, no círculos.
- Cuando salen pegadas, los bordes se mezclan y la detección de círculos falla.
- Es sensible a reflejos y bordes del fondo, lo que genera círculos falsos.

El color azul de las tapas es una característica **mucho más distintiva** que su forma en este escenario.

### …redes neuronales (YOLO, por ejemplo)?
Son muy potentes, pero para este caso no se justifican:
- Requieren **cientos de imágenes etiquetadas** a mano para entrenarse.
- Suelen necesitar **GPU** para correr en tiempo real; esta solución corre a unas 80 fps en una CPU normal.
- Agregan dependencias pesadas (PyTorch, etc.) y son más difíciles de explicar y ajustar.

Como el objeto tiene un color uniforme y distintivo, y el entorno es controlado (una salida de máquina), las técnicas clásicas resuelven el problema con mayor sencillez, rapidez y transparencia. Si en el futuro hubiera tapas de varios colores, fondos azules o condiciones muy variables, una red neuronal sería el siguiente paso natural.

---

## 5. Resumen

| Tecnología / técnica | Función | Justificación principal |
|---|---|---|
| Python | Lenguaje | Estándar en visión artificial, código breve y legible |
| OpenCV | Procesamiento de imagen y video | Completa, gratuita, rápida en CPU |
| NumPy | Cálculo con matrices | Formato nativo de las imágenes en OpenCV |
| ORB + homografía + RANSAC | Estabilizar la cámara | Rápido, libre de patentes, corrige perspectiva |
| Máscara (ROI) | Limitar la zona de análisis | Evita falsos conteos y acelera el proceso |
| Umbral HSV | Detectar el azul | Robusto a cambios de iluminación |
| Morfología | Limpiar la detección | Elimina ruido y rellena brillos |
| k-means | Separar tapas pegadas | Simple y sin entrenamiento |
| Tracking por proximidad | Seguir cada tapa | Suficiente para movimiento lento y predecible |
| Cruce de línea + histéresis | Contar una vez cada tapa | Estándar industrial, evita dobles conteos |

---

## 6. Glosario rápido

- **Cuadro (frame):** cada una de las imágenes que forman un video (aquí, 30 por segundo).
- **ROI / máscara:** región de interés; la parte de la imagen que se analiza.
- **HSV:** forma de representar colores por tono, saturación y brillo.
- **Homografía:** transformación matemática que alinea una imagen con otra vista del mismo plano.
- **RANSAC:** método que estima un modelo ignorando los datos erróneos.
- **k-means:** algoritmo que divide un conjunto de puntos en *k* grupos.
- **Centroide:** el punto central de una figura.
- **Histéresis:** margen de tolerancia que evita cambios de estado por pequeñas variaciones.
