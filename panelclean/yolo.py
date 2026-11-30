"""Detector de texto YOLO para PanelClean.

Carga un modelo YOLOv8 exportado a ONNX y devuelve regiones compatibles con
``panelclean.vision.Region``. Se activa automáticamente si existe
``panelclean/modelo_texto_yolo.onnx``.

La inferencia usa DirectML en Windows (RX 7600) y cae a CPU si no está disponible.
Las páginas se procesan en teselas con solape para no perder texto pequeño.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
import onnxruntime as ort

from . import vision as V

MODELO = Path(__file__).resolve().parent / 'modelo_texto_yolo.onnx'
YOLO_DISPONIBLE = MODELO.exists()
TAMANO = 960  # el modelo fue exportado/exentrenado a este tamaño
SOLAPE = 0.2
PASO = int(TAMANO * (1 - SOLAPE))
CONFIANZA = 0.25
NMS_IOU = 0.5
# Tileo disponible pero desactivado: el modelo fue entrenado con páginas
# completas reducidas a 640 px, así que recortar cambia la escala del texto
# y empeora la medición (131 vs 151 cajas cubiertas en las 10 imágenes).
TILEO = False


@lru_cache(maxsize=1)
def _sesion() -> ort.InferenceSession:
    proveedores = ['DmlExecutionProvider', 'CPUExecutionProvider']
    return ort.InferenceSession(str(MODELO), providers=proveedores)


def _letterbox(image: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Ajusta la imagen a TAMANO×TAMANO sin deformar, con relleno gris."""
    alto, ancho = image.shape[:2]
    escala = min(TAMANO / ancho, TAMANO / alto)
    nuevo_ancho = int(round(ancho * escala))
    nuevo_alto = int(round(alto * escala))
    img = cv2.resize(image, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_LINEAR)
    lienzo = np.full((TAMANO, TAMANO, 3), 114, np.uint8)
    dx = (TAMANO - nuevo_ancho) // 2
    dy = (TAMANO - nuevo_alto) // 2
    lienzo[dy : dy + nuevo_alto, dx : dx + nuevo_ancho] = img
    return lienzo, escala, dx, dy


def _ventanas(alto: int, ancho: int) -> Iterator[tuple[int, int, int, int]]:
    """Recortes TAMANO×TAMANO con solape, cubriendo toda la página.

    Devuelve (x1, y1, x2, y2) en coordenadas de la imagen original.
    """
    if ancho <= TAMANO and alto <= TAMANO:
        yield 0, 0, ancho, alto
        return

    xs = list(range(0, max(1, ancho - TAMANO + 1), PASO))
    if not xs or xs[-1] != ancho - TAMANO:
        xs.append(ancho - TAMANO)
    ys = list(range(0, max(1, alto - TAMANO + 1), PASO))
    if not ys or ys[-1] != alto - TAMANO:
        ys.append(alto - TAMANO)
    for y1 in ys:
        for x1 in xs:
            yield x1, y1, min(ancho, x1 + TAMANO), min(alto, y1 + TAMANO)


def _predecir(imagen: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Salida cruda del ONNX para un recorte, ya filtrada por confianza.

    Devuelve (predicciones, escala, dx, dy) con predicciones de forma (n, 5):
    centro x, centro y, ancho, alto y confianza, en píxeles del recorte.
    """
    entrada, escala, dx, dy = _letterbox(imagen)
    rgb = cv2.cvtColor(entrada, cv2.COLOR_BGR2RGB)
    tensor = np.transpose(rgb, (2, 0, 1))[None].astype(np.float32) / 255.0

    sesion = _sesion()
    nombre = sesion.get_inputs()[0].name
    salida = sesion.run(None, {nombre: tensor})[0]
    predicciones = salida[0]  # (5, 8400): cx, cy, w, h, conf

    seleccion = predicciones[4] >= CONFIANZA
    return predicciones[:, seleccion].T, escala, dx, dy


def detectar_texto_yolo(
    image: np.ndarray, papel: Optional[np.ndarray] = None
) -> list[V.Region]:
    """Texto detectado por YOLO como regiones ya puntuadas.

    Procesa la página en teselas y aplica un único NMS global, para que los
    textos pequeños no se pierdan al reducir la página entera a 640 px.
    Si se pasa ``papel``, rellena el campo ``papel`` de cada región.
    """
    if not YOLO_DISPONIBLE:
        return []

    alto, ancho = image.shape[:2]
    cajas: list[list[int]] = []
    confs: list[float] = []

    ventanas = _ventanas(alto, ancho) if TILEO else [(0, 0, ancho, alto)]
    for x1, y1, x2, y2 in ventanas:
        recorte = image[y1:y2, x1:x2]
        predicciones, escala, dx, dy = _predecir(recorte)
        if predicciones.size == 0:
            continue
        for cx, cy, w, h, conf in predicciones:
            x = (cx - dx) / escala + x1
            y = (cy - dy) / escala + y1
            bw = w / escala
            bh = h / escala
            xa = int(round(max(0, x - bw / 2)))
            ya = int(round(max(0, y - bh / 2)))
            xb = int(round(min(ancho, x + bw / 2)))
            yb = int(round(min(alto, y + bh / 2)))
            if xb - xa < 8 or yb - ya < 8:
                continue
            cajas.append([xa, ya, xb - xa, yb - ya])
            confs.append(float(conf))

    if not cajas:
        return []

    indices = cv2.dnn.NMSBoxes(cajas, confs, CONFIANZA, NMS_IOU)
    if len(indices) == 0:
        return []
    indices = np.asarray(indices).ravel()

    regiones = []
    for i in indices:
        x, y, w, h = cajas[i]
        r = V.Region(x, y, w, h, origin='Detectada', confianza=confs[i])
        if papel is not None:
            r.papel = V._papel_alrededor(papel, (x, y, x + w, y + h))
        regiones.append(r)
    regiones.sort(key=lambda r: (r.y, r.x))
    for n, r in enumerate(regiones, 1):
        r.id = n
    return regiones
