# Contador de tapas por visión artificial

Programa en Python que **cuenta automáticamente las tapas azules** que salen de una máquina en una línea de producción, usando un video o una cámara en vivo. Detecta cada tapa por su color, la sigue cuadro a cuadro y la cuenta cuando cruza una línea virtual.

![Demostración del contador](images/demo.jpg)

*Panel superior izquierdo: total de tapas, tapas en el último minuto, ritmo (tapas/min) y tiempo. Recuadro inferior: lo que "ve" el algoritmo (zona estabilizada, píxeles detectados en rojo). Sobre el video: máscara en verde, línea de conteo y cada tapa con su ID y trayectoria.*

---

## ¿Cómo funciona?

Por cada cuadro del video se ejecutan cinco pasos:

| Paso | Qué hace | Técnica |
|---|---|---|
| 1. **Estabilizar** | Compensa el movimiento de la cámara alineando cada cuadro con el primero. | Puntos ORB + homografía con RANSAC |
| 2. **Enmascarar** | Analiza solo la zona donde salen las tapas (ROI). | Polígono de 4 esquinas |
| 3. **Detectar** | Encuentra las tapas por su color azul y separa las que vienen pegadas. | Umbral HSV, morfología, contornos, k-means |
| 4. **Seguir** | Asigna un ID a cada tapa y la sigue entre cuadros. | Vecino más cercano con predicción de velocidad |
| 5. **Contar** | Suma 1 cuando una tapa cruza la línea de entrada a salida. | Distancia con signo + margen de histéresis |

La explicación detallada (y en lenguaje sencillo) de cada tecnología y por qué se eligió está en **[docs/TECNOLOGIAS.md](docs/TECNOLOGIAS.md)**.

---

## Estructura del proyecto

```
circle-detection/
├── src/
│   └── main.py              # Programa principal (todo el pipeline)
├── videos/
│   └── tapas.mp4            # Video de ejemplo
├── images/
│   └── demo.jpg             # Captura del resultado
├── results/
│   └── conteos_ejemplo.csv  # Ejemplo de salida CSV
├── docs/
│   └── TECNOLOGIAS.md       # Tecnologías utilizadas y justificación
├── requirements.txt         # Dependencias para pip
├── environment.yml          # Entorno para conda
└── README.md
```

---

## Instalación

Requiere **Python 3.8 o superior**.

**Opción A: con pip**

```bash
git clone https://github.com/Maxcizo/circle-detection.git
cd circle-detection
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Opción B: con conda**

```bash
conda env create -f environment.yml
conda activate circle-detection
```

---

## Uso

Todos los comandos se ejecutan desde la raíz del repositorio.

```bash
# Procesar el video de ejemplo y ver el resultado en una ventana
python src/main.py --video videos/tapas.mp4

# Guardar el video anotado y un CSV con cada conteo
python src/main.py --video videos/tapas.mp4 --salida results/resultado.mp4 --csv results/conteos.csv

# Marcar la zona de conteo con 4 clics (se guarda y se reutiliza después)
python src/main.py --video videos/tapas.mp4 --elegir-mascara

# Usar la webcam (cámara fija, sin estabilización)
python src/main.py --video 0 --sin-estabilizar

# Sin ventanas (servidores o SSH)
python src/main.py --video videos/tapas.mp4 --sin-ventana --csv results/conteos.csv
```

### Opciones

| Opción | Descripción |
|---|---|
| `--video` | Ruta del video, o un número (`0`, `1`…) para usar una cámara. **Obligatorio.** |
| `--salida` | Guarda el video con las anotaciones (ej. `results/resultado.mp4`). |
| `--csv` | Guarda un registro de cada tapa contada: número, tiempo (s), cuadro e ID. |
| `--elegir-mascara` | Abre el primer cuadro para marcar la zona con el mouse: 2 clics en el lado de **entrada** y 2 en el de **salida**. Se guarda en `<video>_mascara.json`. |
| `--sin-estabilizar` | Desactiva la estabilización (para cámaras fijas; más rápido). |
| `--sin-ventana` | No muestra ventanas. |

**Teclas en la ventana:** `ESC` = salir · `ESPACIO` = pausa.

### Calibración

Los parámetros principales están al inicio de `src/main.py`:

- `AZUL_MIN` / `AZUL_MAX`: rango de color HSV de las tapas. Cámbialo para contar tapas de otro color.
- `AREA_TAPA`: área típica de una tapa en píxeles (sirve para separar tapas pegadas).
- `DIST_MAX`: cuánto puede moverse una tapa entre dos cuadros.
- `POS_LINEA`: posición de la línea de conteo dentro de la máscara (0 = entrada, 1 = salida).

Los parámetros de tamaño se **reescalan automáticamente** según el tamaño de la máscara, así que funcionan con distintas resoluciones o distancias de cámara.

---

## Resultados con el video de ejemplo

Con el video incluido (848×480, 30 fps, 63.7 s):

```
Tapas contadas: 22 en 63.7 s -> 20.7 tapas/min
  minuto 1: 20 tapas
  minuto 2: 2 tapas (parcial, 3.7 s)
```

El procesamiento corre a unas 80 fps en una CPU normal, más rápido que el tiempo real, sin necesidad de GPU.

---

## Tecnologías

- **[Python](https://www.python.org/)**: lenguaje del proyecto.
- **[OpenCV](https://opencv.org/)**: lectura de video, procesamiento de imagen y visión artificial.
- **[NumPy](https://numpy.org/)**: cálculo numérico con matrices y vectores.

Ver **[docs/TECNOLOGIAS.md](docs/TECNOLOGIAS.md)** para la explicación completa.
