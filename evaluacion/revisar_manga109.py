"""Revisa el detector actual de PanelClean con páginas de Manga109.

No entrena ni cambia el modelo: mide qué tan bien el modelo ya guardado
(``panelclean/modelo_texto.yml``) marca los textos anotados por Manga109. Separa
los textos según ``detect_bubbles`` los considere dentro de un globo, porque los
diálogos dibujados directamente en la página son los que pueden confundirse con
onomatopeyas. También cuenta cuántas onomatopeyas de ``annotations_COO`` quedarían
propuestas o limpiadas por error.

Uso, desde la raíz del repositorio:
    .venv\\Scripts\\python -m evaluacion.revisar_manga109 --paginas 60
    .venv\\Scripts\\python -m evaluacion.revisar_manga109 --modelo panelclean/modelo_texto_manga109.yml
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from panelclean import vision as V

from . import cajas as K
from . import manga109 as M

RESULTADOS = Path(__file__).resolve().parent / 'resultados' / 'manga109_revision.png'
# Un texto se considera "en globo" si al menos esta parte de su caja cae dentro
# de un interior detectado por detect_bubbles.
FRACCION_GLOBO = 0.25


def _caja(d: dict) -> tuple[int, int, int, int]:
    x, y, w, h = (int(d[k]) for k in ('x', 'y', 'w', 'h'))
    return x, y, x + w, y + h


def _recortar(caja: tuple[int, int, int, int], forma: tuple[int, int]):
    x1, y1, x2, y2 = caja
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(forma[1], x2), min(forma[0], y2)
    return x1, y1, x2, y2


def _paginas(datos: list[dict], cantidad: int, semilla: int):
    """Páginas al azar: una por libro y, si se piden más, otra ronda por libro.

    Con ``cantidad`` menor o igual que el número de libros se conserva el
    comportamiento de siempre (una página por libro).
    """
    rng = random.Random(semilla)
    por_libro = []
    for libro in datos:
        candidatas = [
            p for p in libro['pages']
            if (M.RAIZ / p['image_paths']['ja']).exists()
        ]
        if candidatas:
            por_libro.append((libro['book_title'], candidatas))

    if cantidad <= len(por_libro):
        elegidas = [
            (titulo, rng.choice(candidatas))
            for titulo, candidatas in por_libro
        ]
        rng.shuffle(elegidas)
        return elegidas[:cantidad]

    for _, candidatas in por_libro:
        rng.shuffle(candidatas)
    elegidas = []
    for i in range(max((len(c) for _, c in por_libro), default=0)):
        for titulo, candidatas in por_libro:
            if i < len(candidatas):
                elegidas.append((titulo, candidatas[i]))
                if len(elegidas) >= cantidad:
                    rng.shuffle(elegidas)
                    return elegidas
    rng.shuffle(elegidas)
    return elegidas


def _fraccion_en_globo(
    caja: tuple[int, int, int, int], interior: np.ndarray
) -> float:
    x1, y1, x2, y2 = _recortar(caja, interior.shape)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(interior[y1:y2, x1:x2].mean())


def _dibujar(
    imagen: np.ndarray,
    textos: list[tuple[int, int, int, int]],
    hallados: set[int],
    onomatopeyas: list[tuple[int, int, int, int]],
    limpias: list[tuple[int, int, int, int]],
    dudosas: list[tuple[int, int, int, int]],
    ancho: int = 520,
) -> np.ndarray:
    """Miniatura con textos (verde/rojo), onomatopeyas (amarillo) y detecciones."""
    alto = max(1, round(imagen.shape[0] * ancho / imagen.shape[1]))
    img = cv2.resize(imagen, (ancho, alto), interpolation=cv2.INTER_AREA)
    k = ancho / imagen.shape[1]

    def escala(c):
        x1, y1, x2, y2 = c
        return (
            int(round(x1 * k)), int(round(y1 * k)),
            int(round(x2 * k)), int(round(y2 * k)),
        )

    for c in onomatopeyas:
        cv2.rectangle(img, escala(c)[:2], escala(c)[2:], (0, 210, 255), 1)
    for i, c in enumerate(textos):
        cv2.rectangle(
            img, escala(c)[:2], escala(c)[2:],
            (60, 200, 60) if i in hallados else (60, 60, 235), 1,
        )
    for c in dudosas:
        cv2.rectangle(img, escala(c)[:2], escala(c)[2:], (40, 150, 255), 2)
    for c in limpias:
        cv2.rectangle(img, escala(c)[:2], escala(c)[2:], (220, 60, 220), 2)
    return img


def revisar(
    datos: list[dict],
    paginas: int = 60,
    umbral: float = V.CONFIANZA_LIMPIAR,
    semilla: int = 2026,
    salida_imagen: Path | None = RESULTADOS,
    max_dibujos: int = 6,
    modelo=None,
) -> dict:
    """Mide precisión/recall y separa textos en globo, sin globo y onomatopeyas."""
    muestra = _paginas(datos, paginas, semilla)
    totales = {'globo': 0, 'sin_globo': 0}
    hallados = {'globo': 0, 'sin_globo': 0}
    propuestos = {'globo': 0, 'sin_globo': 0}
    totales_papel = {'papel': 0, 'dibujo': 0}
    hallados_papel = {'papel': 0, 'dibujo': 0}
    detecciones = corretas = falsas_ono = 0
    ono_totales = ono_limpiadas = ono_propuestas = 0
    ono_totales_papel = {'papel': 0, 'dibujo': 0}
    ono_limpiadas_papel = {'papel': 0, 'dibujo': 0}
    dibujos: list[np.ndarray] = []

    for titulo, pagina in muestra:
        ruta = M.RAIZ / pagina['image_paths']['ja']
        imagen = V.bgr_from_file(str(ruta))
        regiones = V.detectar_texto(imagen, modelo=modelo)
        cajas_detectadas = [
            (r.x, r.y, r.x + r.w, r.y + r.h) for r in regiones
        ]
        limpias = [
            c for r, c in zip(regiones, cajas_detectadas)
            if r.confianza >= umbral
        ]
        propuestas = [
            c for r, c in zip(regiones, cajas_detectadas)
            if r.confianza >= V.CONFIANZA_PROPONER
        ]
        textos = [_caja(t) for t in pagina['text']]
        onomatopeyas = [_caja(o) for o in pagina.get('ignorar', ())]

        indice_limpio = {
            i for i, c in enumerate(limpias)
            if K.texto_del_candidato(c, textos) >= 0
        }
        # Índice del texto anotado que corresponde a cada detección segura.
        textos_hallados: set[int] = set()
        textos_propuestos: set[int] = set()
        for c in limpias:
            k = K.texto_del_candidato(c, textos)
            if k >= 0:
                textos_hallados.add(k)
        for c in propuestas:
            k = K.texto_del_candidato(c, textos)
            if k >= 0:
                textos_propuestos.add(k)

        interior = V.interior_de_globos(imagen)
        papel = V.papel_de_pagina(imagen)
        for i, c in enumerate(textos):
            categoria = (
                'globo'
                if _fraccion_en_globo(c, interior) >= FRACCION_GLOBO
                else 'sin_globo'
            )
            totales[categoria] += 1
            hallados[categoria] += i in textos_hallados
            propuestos[categoria] += i in textos_propuestos

            categoria_papel = 'papel' if V._papel_alrededor(papel, c) else 'dibujo'
            totales_papel[categoria_papel] += 1
            hallados_papel[categoria_papel] += i in textos_hallados

        detecciones += len(limpias)
        corretas += len(indice_limpio)
        falsas_ono += sum(
            any(K.acierta(c, o) for o in onomatopeyas)
            and K.texto_del_candidato(c, textos) < 0
            for c in limpias
        )
        ono_totales += len(onomatopeyas)
        for o in onomatopeyas:
            categoria_papel = 'papel' if V._papel_alrededor(papel, o) else 'dibujo'
            ono_totales_papel[categoria_papel] += 1
            if any(K.acierta(c, o) for c in limpias):
                ono_limpiadas += 1
                ono_limpiadas_papel[categoria_papel] += 1
            ono_propuestas += any(K.acierta(c, o) for c in propuestas)

        if len(dibujos) < max_dibujos:
            dibujos.append(
                _dibujar(
                    imagen, textos, textos_hallados, onomatopeyas,
                    limpias, [c for c in propuestas if c not in limpias],
                )
            )

    if salida_imagen is not None and dibujos:
        salida_imagen = Path(salida_imagen)
        salida_imagen.parent.mkdir(parents=True, exist_ok=True)
        columnas = 2
        filas = (len(dibujos) + columnas - 1) // columnas
        w, h = dibujos[0].shape[1], dibujos[0].shape[0]
        lienzo = np.full((filas * h, columnas * w, 3), 245, np.uint8)
        for i, img in enumerate(dibujos):
            y, x = divmod(i, columnas)
            lienzo[y * h : y * h + img.shape[0], x * w : x * w + img.shape[1]] = img
        cv2.imwrite(str(salida_imagen), lienzo)

    return {
        'paginas': len(muestra),
        'precision': corretas / max(1, detecciones),
        'recall_globo': hallados['globo'] / max(1, totales['globo']),
        'recall_sin_globo': hallados['sin_globo'] / max(1, totales['sin_globo']),
        'propuesto_globo': propuestos['globo'] / max(1, totales['globo']),
        'propuesto_sin_globo': propuestos['sin_globo'] / max(1, totales['sin_globo']),
        'recall_papel': hallados_papel['papel'] / max(1, totales_papel['papel']),
        'recall_dibujo': hallados_papel['dibujo'] / max(1, totales_papel['dibujo']),
        'textos_globo': totales['globo'],
        'textos_sin_globo': totales['sin_globo'],
        'textos_papel': totales_papel['papel'],
        'textos_dibujo': totales_papel['dibujo'],
        'onomatopeyas': ono_totales,
        'ono_limpiadas': ono_limpiadas,
        'ono_propuestas': ono_propuestas,
        'ono_limpiadas_papel': ono_limpiadas_papel['papel'],
        'ono_limpiadas_dibujo': ono_limpiadas_papel['dibujo'],
        'ono_papel': ono_totales_papel['papel'],
        'ono_dibujo': ono_totales_papel['dibujo'],
        'falsas_ono': falsas_ono,
        'detecciones': detecciones,
        'imagen': str(salida_imagen) if salida_imagen is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Revisa el detector actual con páginas de Manga109.'
    )
    parser.add_argument('--json', type=Path, default=M.SALIDA)
    parser.add_argument('--paginas', type=int, default=60)
    parser.add_argument('--umbral', type=float, default=V.CONFIANZA_LIMPIAR)
    parser.add_argument('--semilla', type=int, default=2026)
    parser.add_argument('--sin-imagen', action='store_true')
    parser.add_argument(
        '--modelo', type=Path, help='modelo a revisar (por defecto, el oficial)'
    )
    args = parser.parse_args()

    if args.modelo and not args.modelo.exists():
        raise SystemExit(f'No existe el modelo {args.modelo}')
    modelo = V.cargar_modelo(args.modelo) if args.modelo else None

    if args.json.exists():
        datos = json.loads(args.json.read_text(encoding='utf-8'))
    else:
        print(f'No existe {args.json}; convirtiendo las anotaciones...')
        datos, avisos = M.convertir()
        for aviso in avisos:
            print(f'  Aviso: {aviso}')

    r = revisar(
        datos,
        paginas=args.paginas,
        umbral=args.umbral,
        semilla=args.semilla,
        salida_imagen=None if args.sin_imagen else RESULTADOS,
        modelo=modelo,
    )
    print(f"Páginas revisadas: {r['paginas']} · umbral {args.umbral:.2f}")
    print(
        f"Precisión: {r['precision']:.0%} "
        f"({r['detecciones']} regiones limpiadas)"
    )
    print(
        f"Texto en globo: {r['recall_globo']:.0%} limpio · "
        f"{r['propuesto_globo']:.0%} propuesto "
        f"({r['textos_globo']} cajas)"
    )
    print(
        f"Texto sin globo: {r['recall_sin_globo']:.0%} limpio · "
        f"{r['propuesto_sin_globo']:.0%} propuesto "
        f"({r['textos_sin_globo']} cajas)"
    )
    print(
        f"Texto sobre papel claro: {r['recall_papel']:.0%} · "
        f"sobre dibujo: {r['recall_dibujo']:.0%} "
        f"({r['textos_papel']} y {r['textos_dibujo']} cajas)"
    )
    print(
        f"Onomatopeyas marcadas por error: {r['ono_limpiadas']} limpias · "
        f"{r['ono_propuestas']} propuestas de {r['onomatopeyas']} "
        f"({r['falsas_ono']} regiones limpiadas)"
    )
    print(
        f"  con papel claro: {r['ono_limpiadas_papel']}/{r['ono_papel']} · "
        f"sobre dibujo: {r['ono_limpiadas_dibujo']}/{r['ono_dibujo']}"
    )
    if r['imagen']:
        print(f"Muestra visual: {r['imagen']}")


if __name__ == '__main__':
    main()
