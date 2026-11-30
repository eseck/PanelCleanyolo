"""Detector de texto YOLO para PanelClean.

Carga un modelo YOLOv8 exportado a ONNX y devuelve regiones compatibles con
``panelclean.vision.Region``. Se activa automáticamente si existe
``panelclean/modelo_texto_yolo.onnx``.

La inferencia usa ONNX Runtime con los proveedores disponibles en cada equipo.
La página completa se ajusta a TAMANO×TAMANO sin deformar y se procesa de una vez.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

from . import vision as V

MODELO = Path(__file__).resolve().parent / 'modelo_texto_yolo.onnx'
YOLO_DISPONIBLE = MODELO.exists()
TAMANO = 960  # el modelo fue exportado/entrenado a este tamaño
CONFIANZA = 0.25
NMS_IOU = 0.5


@lru_cache(maxsize=1)
def _sesion() -> ort.InferenceSession:
    """Sesión ONNX en CPU, con el mismo comportamiento en Windows y Linux."""
    return ort.InferenceSession(str(MODELO), providers=['CPUExecutionProvider'])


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


def _predecir(imagen: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Salida cruda del ONNX, ya filtrada por confianza.

    Devuelve (predicciones, escala, dx, dy) con predicciones de forma (n, 5):
    centro x, centro y, ancho, alto y confianza, en píxeles de la imagen.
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

    Procesa la página completa y aplica NMS. Si se pasa ``papel``, rellena el
    campo ``papel`` de cada región igual que hace el detector clásico.
    """
    if not YOLO_DISPONIBLE:
        return []

    alto, ancho = image.shape[:2]
    predicciones, escala, dx, dy = _predecir(image)
    if predicciones.size == 0:
        return []

    cajas: list[list[int]] = []
    confs: list[float] = []
    for cx, cy, w, h, conf in predicciones:
        x = (cx - dx) / escala
        y = (cy - dy) / escala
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
