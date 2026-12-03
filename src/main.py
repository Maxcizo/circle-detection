#!/usr/bin/env python3
"""
Contador de tapas por visión artificial
=======================================

Cuenta en tiempo real las tapas azules que salen de una máquina, a partir de un
video o de una cámara en vivo. Solo se analiza una zona de interés (máscara/ROI)
y se suma una tapa cada vez que una de ellas cruza la línea de conteo.

Flujo de procesamiento (por cada cuadro del video):

  1. Estabilización
     La cámara puede moverse ligeramente. Cada cuadro se alinea con el primero
     mediante una homografía calculada con puntos característicos ORB + RANSAC,
     de modo que la máscara siempre cae sobre la misma zona física.
  2. Máscara (ROI)
     Solo se procesa el polígono donde salen las tapas. Esto reduce falsos
     positivos y acelera el cálculo.
  3. Detección
     Las tapas son azules: umbral de color en el espacio HSV, limpieza
     morfológica (apertura + cierre) y extracción de contornos. Si varias tapas
     aparecen pegadas en una sola mancha, se separan con k-means.
  4. Seguimiento
     Cada tapa recibe un ID y se asocia, cuadro a cuadro, con la detección más
     cercana a su posición predicha (posición + velocidad).
  5. Conteo
     Cuando una tapa pasa del lado de entrada al lado de salida de la línea
     (situada a la mitad de la máscara), se suma 1. Cada tapa se cuenta una sola vez.

Uso (desde la raíz del repositorio):
  python src/main.py --video videos/tapas.mp4
  python src/main.py --video videos/tapas.mp4 --salida results/resultado.mp4 --csv results/conteos.csv
  python src/main.py --video videos/tapas.mp4 --elegir-mascara   # marcar la máscara con 4 clics
     (se guarda en videos/tapas_mascara.json y se reutiliza automáticamente después)
  python src/main.py --video 0 --sin-estabilizar                 # webcam o cámara fija

Teclas en la ventana: ESC = salir, ESPACIO = pausa.

Dependencias: Python 3, OpenCV (cv2) y NumPy.
"""
import argparse
import csv
import json
import os
import time
from collections import deque

import cv2
import numpy as np

# =============================================================================
# PARÁMETROS DE CONFIGURACIÓN
# Valores calibrados para el video de ejemplo (1280x720). Al ejecutar, los
# parámetros de tamaño se reescalan automáticamente según el tamaño de la máscara.
# =============================================================================

# Esquinas de la máscara en el PRIMER cuadro del video (píxeles).
# Orden: 1 y 2 = lado por donde ENTRAN las tapas; 3 y 4 = lado por donde SALEN
# (3 queda frente a 2 y 4 frente a 1). La línea de conteo cruza la máscara entre ambos.
MASCARA = [(386, 487), (516, 410), (573, 504), (443, 591)]
MASCARA_RES = (1280, 720)  # Resolución del video en el que se tomaron esas esquinas.

# Rango de color HSV del azul de las tapas. En OpenCV el tono (H) va de 0 a 179.
AZUL_MIN = (95, 70, 50)
AZUL_MAX = (130, 255, 255)

AREA_MIN = 150             # px²: manchas más pequeñas se descartan (ruido, tapas cortadas en el borde).
AREA_TAPA = 450            # px²: área típica de una tapa dentro de la máscara.
DIST_MAX = 20              # px: desplazamiento máximo de una tapa entre dos cuadros consecutivos.
MAX_PERDIDO = 20           # Cuadros que se recuerda una tapa que dejó de detectarse.
MARGEN = 3                 # px de tolerancia a cada lado de la línea (histéresis contra rebotes).
POS_LINEA = 0.5            # Posición de la línea: 0 = entrada de la máscara, 1 = salida.
# =============================================================================

# Elemento estructurante elíptico de 5x5 para las operaciones morfológicas.
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


class Estabilizador:
    """Compensa el movimiento de la cámara alineando cada cuadro con uno de referencia.

    Detecta puntos característicos ORB en el cuadro actual y en el de referencia
    (el primero del video), los empareja por fuerza bruta y estima con RANSAC la
    homografía H que lleva el cuadro actual al sistema de coordenadas de la
    referencia.

    Args:
        referencia: Cuadro BGR que sirve como sistema de coordenadas fijo.
        escala: Factor de reducción de la imagen para buscar puntos. Trabajar a
            menor resolución es mucho más rápido con una pérdida mínima de precisión.
    """

    def __init__(self, referencia, escala=0.5):
        self.escala = escala
        self.orb = cv2.ORB_create(1500)  # Hasta 1500 puntos característicos por imagen.
        # Distancia de Hamming porque ORB genera descriptores binarios;
        # crossCheck=True conserva solo emparejamientos mutuamente consistentes.
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.kp_ref, self.des_ref = self._puntos(referencia)
        # Matrices para convertir coordenadas entre la imagen reducida y la completa.
        self.S = np.diag([escala, escala, 1.0])
        self.S_inv = np.linalg.inv(self.S)
        self.H = np.eye(3)  # Última homografía válida (identidad al inicio).

    def _puntos(self, img):
        """Detecta puntos ORB y sus descriptores sobre una versión reducida de `img`."""
        # Buscar en la imagen reducida es ~4 veces más rápido y casi igual de preciso.
        chica = cv2.resize(img, None, fx=self.escala, fy=self.escala)
        return self.orb.detectAndCompute(cv2.cvtColor(chica, cv2.COLOR_BGR2GRAY), None)

    def homografia(self, frame):
        """Calcula la homografía (3x3) que alinea `frame` con el cuadro de referencia.

        Si no hay suficientes puntos o emparejamientos confiables, devuelve la
        última homografía válida para evitar saltos bruscos en la imagen.
        """
        kp, des = self._puntos(frame)
        if des is not None and len(kp) >= 10:
            matches = self.matcher.match(des, self.des_ref)
            if len(matches) >= 10:
                src = np.float32([kp[m.queryIdx].pt for m in matches])
                dst = np.float32([self.kp_ref[m.trainIdx].pt for m in matches])
                # RANSAC descarta emparejamientos erróneos (umbral de reproyección: 2 px).
                H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
                if H is not None and inliers.sum() >= 30:
                    # H se calculó en la imagen reducida; se lleva a tamaño completo: S⁻¹·H·S.
                    self.H = self.S_inv @ H @ self.S
        return self.H  # Si la estimación falla, se reutiliza la última homografía válida.


def detectar_tapas(roi, mascara_roi):
    """Detecta las tapas azules dentro de la máscara.

    Args:
        roi: Recorte BGR (ya estabilizado) que contiene la zona de la máscara.
        mascara_roi: Imagen binaria (0/255) del mismo tamaño que `roi`; 255 dentro del polígono.

    Returns:
        Tupla ``(centros, binaria)``: lista de centros ``(x, y)`` de cada tapa en
        coordenadas del recorte, e imagen binaria de los píxeles detectados como azul.
    """
    # 1. Segmentación por color: HSV separa el tono de la iluminación, lo que hace
    #    el umbral más robusto que trabajar directamente en BGR.
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    azul = cv2.inRange(hsv, AZUL_MIN, AZUL_MAX)
    azul = cv2.bitwise_and(azul, mascara_roi)               # Solo lo que está dentro de la máscara.
    # 2. Limpieza morfológica.
    azul = cv2.morphologyEx(azul, cv2.MORPH_OPEN, KERNEL)   # Apertura: elimina puntos sueltos.
    azul = cv2.morphologyEx(azul, cv2.MORPH_CLOSE, KERNEL)  # Cierre: rellena huecos (brillos).
    # 3. Cada mancha conectada es un candidato a tapa.
    contornos, _ = cv2.findContours(azul, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centros = []
    for c in contornos:
        area = cv2.contourArea(c)
        if area < AREA_MIN:
            continue
        # Estimación de cuántas tapas hay en la mancha a partir de su área (máximo 4).
        n = min(4, round(area / AREA_TAPA)) if area > 1.8 * AREA_TAPA else 1
        if n == 1:
            # Una sola tapa: su centro es el centroide del contorno (momentos de imagen).
            M = cv2.moments(c)
            centros.append((M["m10"] / M["m00"], M["m01"] / M["m00"]))
        else:
            # Varias tapas pegadas en una sola mancha: se separan agrupando
            # sus píxeles con k-means en `n` grupos; cada centro es una tapa.
            blob = np.zeros_like(azul)
            cv2.drawContours(blob, [c], -1, 255, -1)
            ys, xs = np.nonzero(blob)
            pts = np.float32(np.column_stack([xs, ys]))
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
            _, _, centers = cv2.kmeans(pts, n, None, crit, 3, cv2.KMEANS_PP_CENTERS)
            centros += [tuple(p) for p in centers]
    return centros, azul


class Seguidor:
    """Rastreador multiobjeto por proximidad con detección de cruce de línea.

    Asigna un ID a cada tapa, la sigue entre cuadros con un modelo de velocidad
    constante y reporta el momento en que cruza la línea de conteo en el sentido
    entrada → salida. Cada tapa se cuenta como máximo una vez.

    Args:
        p1, p2: Extremos de la línea de conteo (coordenadas del recorte).
        punto_entrada: Cualquier punto del lado de entrada; define la orientación de la línea.
    """

    def __init__(self, p1, p2, punto_entrada):
        self.p1 = np.float32(p1)
        d = np.float32(p2) - self.p1
        # Vector normal unitario a la línea (dirección perpendicular).
        self.normal = np.float32([-d[1], d[0]]) / np.linalg.norm(d)
        if self.lado(punto_entrada) > 0:  # Se orienta para que el lado de entrada sea el negativo.
            self.normal = -self.normal
        # Estado de cada tapa activa: posición, velocidad, cuadros perdida,
        # si ya fue contada, lado de la línea en que está y rastro reciente.
        self.tapas = {}
        self.siguiente_id = 0

    def lado(self, p):
        """Distancia con signo del punto `p` a la línea: negativa = lado de entrada."""
        return float(np.dot(np.float32(p) - self.p1, self.normal))

    @staticmethod
    def _estado(s):
        """Clasifica una distancia con signo: -1 = entrada, 1 = salida, 0 = sobre la línea (zona de margen)."""
        return -1 if s < -MARGEN else (1 if s > MARGEN else 0)

    def actualizar(self, centros):
        """Asocia las detecciones del cuadro actual con las tapas conocidas.

        Args:
            centros: Lista de centros ``(x, y)`` detectados en este cuadro.

        Returns:
            Lista con los IDs de las tapas que acaban de cruzar la línea.
        """
        ids = list(self.tapas)
        # Predicción: dónde debería estar cada tapa ahora (posición + velocidad × cuadros transcurridos).
        predichos = [self.tapas[i]["pos"] + self.tapas[i]["vel"] * (self.tapas[i]["perdido"] + 1)
                     for i in ids]
        # Asociación voraz (greedy): se ordenan todos los pares tapa↔detección por
        # distancia y se aceptan empezando por los más cercanos.
        pares = sorted((float(np.hypot(*(np.float32(c) - pr))), i, j)
                       for i, pr in zip(ids, predichos) for j, c in enumerate(centros))
        usadas, usados_c, cruzaron = set(), set(), []
        for dist, i, j in pares:
            if dist > DIST_MAX:
                break  # Los pares restantes están aún más lejos: ninguno es válido.
            if i in usadas or j in usados_c:
                continue
            usadas.add(i)
            usados_c.add(j)
            t = self.tapas[i]
            nueva = np.float32(centros[j])
            # Velocidad suavizada (media móvil exponencial) para tolerar ruido en la detección.
            t["vel"] = 0.7 * t["vel"] + 0.3 * (nueva - t["pos"]) / (t["perdido"] + 1)
            t["pos"], t["perdido"] = nueva, 0
            t["rastro"].append(tuple(nueva))
            # Cruce válido: estaba del lado de entrada (-1), ahora está del de salida (1)
            # y no se había contado antes.
            e = self._estado(self.lado(nueva))
            if e == 1 and t["estado"] == -1 and not t["contada"]:
                t["contada"] = True
                cruzaron.append(i)
            if e != 0:
                t["estado"] = e  # Dentro del margen se conserva el último lado conocido.
        # Tapas no detectadas en este cuadro: se recuerdan unos cuadros por si reaparecen
        # (oclusiones, reflejos); pasado MAX_PERDIDO se eliminan.
        for i in ids:
            if i not in usadas:
                self.tapas[i]["perdido"] += 1
                if self.tapas[i]["perdido"] > MAX_PERDIDO:
                    del self.tapas[i]
        # Detecciones sin pareja: se registran como tapas nuevas.
        for j, c in enumerate(centros):
            if j not in usados_c:
                p = np.float32(c)
                self.tapas[self.siguiente_id] = dict(
                    pos=p, vel=np.zeros(2, np.float32), perdido=0, contada=False,
                    estado=self._estado(self.lado(p)), rastro=deque([tuple(p)], maxlen=40))
                self.siguiente_id += 1
        return cruzaron


def elegir_mascara(frame):
    """Permite marcar interactivamente las 4 esquinas de la máscara con el mouse.

    Muestra `frame` en una ventana; el usuario hace 2 clics en el lado de entrada
    y 2 en el lado de salida. Teclas: Enter = confirmar, r = reiniciar, ESC = cancelar.

    Returns:
        Lista de 4 tuplas ``(x, y)`` con las esquinas en el orden en que se marcaron.
    """
    puntos = []

    def clic(evento, x, y, flags, param):
        # Callback de OpenCV: guarda la posición de cada clic izquierdo (máximo 4).
        if evento == cv2.EVENT_LBUTTONDOWN and len(puntos) < 4:
            puntos.append((x, y))

    ventana = "Mascara: 2 clics en la ENTRADA, 2 en la SALIDA | Enter=listo  r=borrar"
    print("Marca la mascara: 2 clics del lado por donde ENTRAN las tapas, luego 2 del lado por "
          "donde SALEN (en el mismo orden de giro). Enter = listo, r = borrar, ESC = cancelar")
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(ventana, clic)
    while True:
        # Se redibuja en cada iteración para mostrar los puntos y el polígono en curso.
        vista = frame.copy()
        for k, p in enumerate(puntos):
            cv2.circle(vista, p, 5, (0, 0, 255), -1)
            cv2.putText(vista, str(k + 1), (p[0] + 6, p[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if len(puntos) >= 2:
            cv2.polylines(vista, [np.int32(puntos)], len(puntos) == 4, (0, 255, 0), 2)
        cv2.imshow(ventana, vista)
        tecla = cv2.waitKey(20) & 0xFF
        if tecla in (10, 13) and len(puntos) == 4:  # Enter (LF o CR según el sistema).
            break
        if tecla == ord("r"):
            puntos.clear()
        if tecla == 27:  # ESC
            raise SystemExit("Cancelado")
    cv2.destroyWindow(ventana)
    print("MASCARA =", puntos)
    return puntos


def dibujar(frame, M, pol_roi, linea, seguidor, roi, binaria, textos, destello):
    """Genera la imagen de visualización sobre el cuadro original.

    Dibuja la máscara, la línea de conteo, cada tapa con su ID y rastro, un panel
    con los contadores y un recuadro de diagnóstico con lo que "ve" el algoritmo.

    Args:
        frame: Cuadro original (sin estabilizar).
        M: Homografía que lleva coordenadas del recorte a coordenadas del cuadro original.
        pol_roi: Polígono de la máscara en coordenadas del recorte.
        linea: Extremos de la línea de conteo en coordenadas del recorte.
        seguidor: Instancia de `Seguidor` con las tapas activas.
        roi: Recorte estabilizado de la zona de la máscara.
        binaria: Máscara binaria de detección devuelta por `detectar_tapas`.
        textos: Líneas de texto del panel de contadores.
        destello: Cuadros restantes de resaltado de la línea tras un conteo (> 0 = verde).

    Returns:
        Imagen BGR anotada.
    """
    vista = frame.copy()

    def a_cuadro(pts):
        """Convierte puntos del recorte estabilizado a coordenadas del cuadro original."""
        return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), M).reshape(-1, 2)

    # La línea parpadea en verde durante unos cuadros cada vez que se cuenta una tapa.
    color_linea = (0, 255, 0) if destello else (0, 0, 255)
    cv2.polylines(vista, [np.int32(a_cuadro(pol_roi))], True, (0, 255, 0), 2)
    p1, p2 = np.int32(a_cuadro(linea))
    cv2.line(vista, tuple(map(int, p1)), tuple(map(int, p2)), color_linea, 3)
    for i, t in seguidor.tapas.items():
        if t["perdido"]:
            continue  # Solo se dibujan las tapas detectadas en este cuadro.
        color = (0, 220, 0) if t["contada"] else (0, 165, 255)  # Verde = contada, naranja = pendiente.
        rastro = np.int32(a_cuadro(list(t["rastro"])))
        cv2.polylines(vista, [rastro], False, color, 1)
        cx, cy = map(int, rastro[-1])
        cv2.circle(vista, (cx, cy), 5, color, -1)
        cv2.putText(vista, str(i), (cx + 6, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    # Panel con los contadores (fondo negro, texto blanco; la primera línea más grande).
    cv2.rectangle(vista, (10, 10), (330, 30 + 30 * len(textos)), (0, 0, 0), -1)
    for k, txt in enumerate(textos):
        cv2.putText(vista, txt, (20, 38 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75 if k == 0 else 0.6, (255, 255, 255), 2 if k == 0 else 1)

    # Recuadro de diagnóstico: zona estabilizada con los píxeles detectados teñidos de rojo.
    ins = roi.copy()
    ins[binaria > 0] = (0.5 * ins[binaria > 0] + np.array([0, 0, 127])).astype(np.uint8)
    cv2.polylines(ins, [np.int32(pol_roi)], True, (0, 255, 0), 1)
    cv2.line(ins, tuple(map(int, linea[0])), tuple(map(int, linea[1])), color_linea, 2)
    ins = cv2.resize(ins, None, fx=1.5, fy=1.5)
    y0 = 40 + 30 * len(textos)
    h, w = ins.shape[:2]
    if y0 + h < vista.shape[0] and 10 + w < vista.shape[1]:  # Solo si cabe dentro del cuadro.
        vista[y0:y0 + h, 10:10 + w] = ins
        cv2.rectangle(vista, (10, y0), (10 + w, y0 + h), (255, 255, 255), 1)
    return vista


def main():
    """Punto de entrada: lee argumentos, configura el pipeline y procesa el video cuadro a cuadro."""
    # ------------------------------------------------------------------ Argumentos de línea de comandos
    ap = argparse.ArgumentParser(description="Contador de tapas con mascara y linea de conteo")
    ap.add_argument("--video", required=True, help="ruta del video, o 0 para la webcam")
    ap.add_argument("--salida", help="guardar el video anotado (ej. resultado.mp4)")
    ap.add_argument("--csv", help="guardar cada conteo con su tiempo (ej. conteos.csv)")
    ap.add_argument("--elegir-mascara", action="store_true", help="marcar la mascara con el mouse")
    ap.add_argument("--sin-estabilizar", action="store_true", help="camara fija: no alinear cuadros")
    ap.add_argument("--sin-ventana", action="store_true", help="no mostrar ventanas (p. ej. por SSH)")
    args = ap.parse_args()

    # ------------------------------------------------------------------ Apertura de la fuente de video
    # Un número (p. ej. "0") se interpreta como índice de cámara; cualquier otro valor, como ruta de archivo.
    es_archivo = not args.video.isdigit()
    cap = cv2.VideoCapture(args.video if es_archivo else int(args.video))
    ok, referencia = cap.read()  # El primer cuadro es la referencia para estabilizar y ubicar la máscara.
    if not ok:
        raise SystemExit(f"No se pudo abrir el video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30  # Algunas cámaras reportan 0 fps: se asume 30.

    alto, ancho = referencia.shape[:2]
    print(f"Video: {ancho}x{alto} a {fps:.0f} fps")

    # ------------------------------------------------------------------ Obtención de la máscara
    # Prioridad: 1) marcarla ahora con el mouse, 2) archivo JSON guardado, 3) máscara de ejemplo.
    archivo_mascara = (os.path.splitext(args.video)[0] + "_mascara.json") if es_archivo else "camara_mascara.json"
    if args.elegir_mascara:
        poligono = elegir_mascara(referencia)
        with open(archivo_mascara, "w") as f:
            json.dump(poligono, f)
        print("Mascara guardada en", archivo_mascara)
    elif os.path.exists(archivo_mascara):
        with open(archivo_mascara) as f:  # `with` garantiza que el archivo se cierre.
            poligono = json.load(f)
        print("Usando la mascara guardada en", archivo_mascara)
    else:
        # Máscara de ejemplo definida arriba, escalada a la resolución de este video.
        sx, sy = ancho / MASCARA_RES[0], alto / MASCARA_RES[1]
        poligono = [(x * sx, y * sy) for x, y in MASCARA]
        print("AVISO: usando la mascara de ejemplo. Si no cae en la salida de la maquina, "
              "corre otra vez con --elegir-mascara")
    poligono = np.float32(poligono)

    # ------------------------------------------------------------------ Escalado automático de parámetros
    # Los tamaños (área de una tapa, distancia por cuadro, etc.) se ajustan al tamaño de la máscara,
    # así el programa funciona aunque el video tenga otra resolución o la cámara esté más cerca o lejos.
    # k es el factor lineal; las áreas se escalan con k².
    global AREA_MIN, AREA_TAPA, DIST_MAX, MARGEN
    k = np.sqrt(cv2.contourArea(poligono) / cv2.contourArea(np.float32(MASCARA)))
    AREA_MIN, AREA_TAPA = AREA_MIN * k * k, AREA_TAPA * k * k
    DIST_MAX, MARGEN = DIST_MAX * k, MARGEN * k
    if abs(k - 1) > 0.05:
        print(f"Parametros escalados x{k:.2f} segun el tamano de la mascara")

    # ------------------------------------------------------------------ Región de trabajo (recorte)
    # Se procesa solo el rectángulo que encierra la máscara (+10 px de margen): mucho más rápido
    # que analizar el cuadro completo.
    x, y, w, h = cv2.boundingRect(np.int32(poligono))
    x0, y0, w, h = max(x - 10, 0), max(y - 10, 0), w + 20, h + 20
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)  # Traslación: referencia -> recorte.
    pol_roi = poligono - np.float32([x0, y0])
    mascara_roi = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mascara_roi, [np.int32(np.round(pol_roi))], 255)

    # ------------------------------------------------------------------ Línea de conteo
    # Une los lados 1-4 y 2-3 del polígono a la altura relativa POS_LINEA.
    a, b, c, d = pol_roi
    linea = (a + POS_LINEA * (d - a), b + POS_LINEA * (c - b))
    seguidor = Seguidor(linea[0], linea[1], punto_entrada=(a + b) / 2)

    # ------------------------------------------------------------------ Componentes opcionales
    estab = None if args.sin_estabilizar else Estabilizador(referencia)
    escritor = None
    if args.salida:
        escritor = cv2.VideoWriter(args.salida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))
    if not args.sin_ventana:
        cv2.namedWindow("Conteo de tapas", cv2.WINDOW_NORMAL)

    # ------------------------------------------------------------------ Bucle principal
    eventos = []  # Un registro por tapa contada: (tiempo_s, cuadro, id).
    frame, n_cuadro, destello = referencia, 0, 0
    t_inicio = time.time()
    while ok:
        # Estabilizar + recortar en una sola transformación (T @ H): cuadro -> referencia -> recorte.
        H = estab.homografia(frame) if estab else np.eye(3)
        roi = cv2.warpPerspective(frame, T @ H, (w, h))  # Zona de la máscara, ya estabilizada.
        centros, binaria = detectar_tapas(roi, mascara_roi)
        cruzaron = seguidor.actualizar(centros)

        # Tiempo: en archivos se usa el tiempo del video; en cámara en vivo, el tiempo real.
        t = n_cuadro / fps if es_archivo else time.time() - t_inicio
        for i in cruzaron:
            eventos.append((round(t, 2), n_cuadro, i))
            print(f"[{t:6.1f} s] tapa #{len(eventos)} (id {i})")
        destello = 8 if cruzaron else max(0, destello - 1)  # La línea se resalta durante 8 cuadros.

        # La visualización solo se genera si se va a mostrar o a guardar.
        if escritor or not args.sin_ventana:
            ultimo_min = sum(1 for e in eventos if e[0] > t - 60)
            textos = [f"Tapas: {len(eventos)}",
                      f"Ultimo minuto: {ultimo_min}",
                      (f"Ritmo: {len(eventos) / t * 60:.1f} tapas/min" if t >= 10
                       else "Ritmo: calculando..."),
                      f"t = {t:.1f} s   ({(n_cuadro + 1) / (time.time() - t_inicio):.0f} fps)"]
            vista = dibujar(frame, np.linalg.inv(T @ H), pol_roi, linea, seguidor,
                            roi, binaria, textos, destello)
            if escritor:
                escritor.write(vista)
            if not args.sin_ventana:
                cv2.imshow("Conteo de tapas", vista)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla == 27:           # ESC: terminar.
                    break
                if tecla == ord(" "):     # ESPACIO: pausa hasta la siguiente tecla.
                    cv2.waitKey(0)

        n_cuadro += 1
        ok, frame = cap.read()

    # ------------------------------------------------------------------ Liberación de recursos
    cap.release()
    if escritor:
        escritor.release()
    # Solo se cierran ventanas si se abrieron: en instalaciones sin interfaz gráfica
    # (p. ej. opencv-python-headless o servidores por SSH) esta llamada lanza un error.
    if not args.sin_ventana:
        cv2.destroyAllWindows()

    # ------------------------------------------------------------------ Resumen final
    duracion = n_cuadro / fps if es_archivo else time.time() - t_inicio
    print(f"\nTapas contadas: {len(eventos)} en {duracion:.1f} s "
          f"-> {len(eventos) / max(duracion, 1e-6) * 60:.1f} tapas/min")
    # Desglose por minuto; el último minuto puede ser parcial.
    for m in range(int(np.ceil(duracion / 60))):
        n = sum(1 for e in eventos if m * 60 <= e[0] < (m + 1) * 60)
        resto = min(60.0, duracion - m * 60)
        print(f"  minuto {m + 1}: {n} tapas" + (f" (parcial, {resto:.1f} s)" if resto < 60 else ""))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            csv.writer(f).writerows([("tapa", "tiempo_s", "cuadro", "id")] +
                                    [(k + 1, *e) for k, e in enumerate(eventos)])
        print("Conteos guardados en", args.csv)


if __name__ == "__main__":
    main()
