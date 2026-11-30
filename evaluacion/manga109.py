"""Convierte las anotaciones XML de Manga109 al JSON que entiende PanelClean.

Es una traducción de *formato*, no de idioma: el texto japonés se conserva en
``text_ja``. La estructura de salida imita a ``datasets/open-mantra/annotation.json``
para que pueda leerla el mismo código de medición:

    [ { 'book_title': ..., 'pages': [
        { 'page_index': 1,
          'image_paths': {'ja': 'images/obra/000.jpg'},
          'frame': [{'x': ..., 'y': ..., 'w': ..., 'h': ...}],
          'text':  [{'x': ..., 'y': ..., 'w': ..., 'h': ..., 'text_ja': ...}],
          'ignorar': [...] } ] } ]

Manga109 numera las páginas desde 0 y sus archivos son ``000.jpg``; OpenMantra
numera ``page_index`` desde 1 con ese mismo archivo, así que aquí se suma 1 al
índice para mantener la convención del proyecto.

Las onomatopeyas viven en ``annotations_COO/`` y son polígonos. Se convierten a
su rectángulo envolvente y se guardan en ``ignorar``: PanelClean las trata como
“no cuenta ni como texto ni como no texto”, igual que en las páginas marcadas
con ``marcar.py``.

Uso, desde la raíz del repositorio:
    .venv\\Scripts\\python -m evaluacion.manga109
    .venv\\Scripts\\python -m evaluacion.manga109 --max-paginas 200 --salida prueba.json
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

RAIZ = (
    Path(__file__).resolve().parents[1]
    / 'datasets'
    / 'Manga109_released_2026_05_21'
)
ANOTACIONES = RAIZ / 'annotations'
IMAGENES = RAIZ / 'images'
ONOMATOPEYAS = RAIZ / 'annotations_COO'
SALIDA = RAIZ / 'annotation.json'


def _num(elemento: ET.Element, nombre: str) -> int:
    """Lee un atributo numérico, admitiendo enteros o decimales."""
    valor = elemento.get(nombre)
    if valor is None:
        raise ValueError(f'{elemento.tag} sin atributo {nombre}')
    return int(round(float(valor)))


def caja_de_esquina(elemento: ET.Element) -> tuple[int, int, int, int]:
    """``(x, y, w, h)`` de un elemento con xmin/ymin/xmax/ymax."""
    x1, y1 = _num(elemento, 'xmin'), _num(elemento, 'ymin')
    x2, y2 = _num(elemento, 'xmax'), _num(elemento, 'ymax')
    return x1, y1, x2 - x1, y2 - y1


def caja_de_poligono(elemento: ET.Element) -> tuple[int, int, int, int]:
    """Rectángulo envolvente de un ``onomatopoeia`` (atributos x0..xn, y0..yn)."""
    xs = [
        _num(elemento, f'x{i}')
        for i in range(64)
        if elemento.get(f'x{i}') is not None
    ]
    ys = [
        _num(elemento, f'y{i}')
        for i in range(64)
        if elemento.get(f'y{i}') is not None
    ]
    if not xs or len(xs) != len(ys):
        raise ValueError(f'{elemento.tag} con polígono incompleto')
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def _como_dict(caja: tuple[int, int, int, int], texto: str = '') -> dict:
    x, y, w, h = caja
    d = {'x': x, 'y': y, 'w': w, 'h': h}
    if texto:
        d['text_ja'] = texto
        d['text_en'] = ''
    return d


def onomatopeyas_por_pagina(ruta: Path) -> dict[int, list[tuple[int, int, int, int]]]:
    """Índice ``índice de página -> cajas envolventes de onomatopeya``."""
    if not ruta.exists():
        return {}
    libro = ET.parse(ruta).getroot()
    salida: dict[int, list[tuple[int, int, int, int]]] = {}
    for pagina in libro.iter('page'):
        indice = _num(pagina, 'index')
        salida[indice] = [
            caja_de_poligono(o) for o in pagina.iter('onomatopoeia')
        ]
    return salida


def convertir(
    anotaciones: Path = ANOTACIONES,
    imagenes: Path = IMAGENES,
    coos: Path = ONOMATOPEYAS,
    libros: tuple[str, ...] | None = None,
    max_paginas: int | None = None,
) -> tuple[list[dict], list[str]]:
    """Devuelve ``(datos, avisos)`` con el formato de ``annotation.json``.

    ``libros`` filtra por título exacto; ``max_paginas`` corta después de ese
    número de páginas convertidas (útil para probar sin procesar el dataset completo).
    """
    permitidos = set(libros) if libros else None
    datos: list[dict] = []
    avisos: list[str] = []
    paginas_totales = 0

    for ruta_xml in sorted(anotaciones.glob('*.xml')):
        titulo = ET.parse(ruta_xml).getroot().get('title')
        if not titulo:
            avisos.append(f'{ruta_xml.name}: sin atributo title; se omite')
            continue
        if permitidos is not None and titulo not in permitidos:
            continue

        coo = onomatopeyas_por_pagina(coos / f'{titulo}.xml')
        paginas: list[dict] = []
        for pagina in ET.parse(ruta_xml).getroot().iter('page'):
            if max_paginas is not None and paginas_totales >= max_paginas:
                break
            indice = _num(pagina, 'index')
            relativa = Path('images') / titulo / f'{indice:03d}.jpg'
            if not (imagenes.parent / relativa).exists():
                avisos.append(f'{titulo}: página {indice} sin {relativa.name}; se omite')
                continue

            textos = [
                _como_dict(
                    caja_de_esquina(t),
                    ' '.join((t.text or '').split()),
                )
                for t in pagina.iter('text')
            ]
            ignorar = [
                _como_dict(caja) for caja in coo.get(indice, [])
            ]
            paginas.append(
                {
                    'page_index': indice + 1,  # convención de OpenMantra
                    'image_paths': {'ja': relativa.as_posix()},
                    'width': _num(pagina, 'width'),
                    'height': _num(pagina, 'height'),
                    'frame': [
                        _como_dict(caja_de_esquina(f))
                        for f in pagina.iter('frame')
                    ],
                    'text': textos,
                    'ignorar': ignorar,
                }
            )
            paginas_totales += 1

        if paginas:
            datos.append({'book_title': titulo, 'pages': paginas})
        if max_paginas is not None and paginas_totales >= max_paginas:
            break

    return datos, avisos


def guardar(datos: list[dict], salida: Path = SALIDA) -> None:
    """Escribe el JSON con utf-8 y sin escapar el japonés."""
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(
        json.dumps(datos, ensure_ascii=False, indent=1) + '\n',
        encoding='utf-8',
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Convierte las anotaciones XML de Manga109 a annotation.json.'
    )
    parser.add_argument('--salida', type=Path, default=SALIDA)
    parser.add_argument(
        '--libros', nargs='*', help='Títulos exactos a convertir (por defecto, todos)'
    )
    parser.add_argument(
        '--max-paginas', type=int, help='Máximo de páginas a convertir'
    )
    args = parser.parse_args()

    datos, avisos = convertir(
        libros=tuple(args.libros) if args.libros else None,
        max_paginas=args.max_paginas,
    )
    guardar(datos, args.salida)
    paginas = sum(len(libro['pages']) for libro in datos)
    textos = sum(len(p['text']) for libro in datos for p in libro['pages'])
    ignorar = sum(len(p['ignorar']) for libro in datos for p in libro['pages'])
    print(
        f'{len(datos)} libros · {paginas} páginas · {textos} textos · '
        f'{ignorar} onomatopeyas ignoradas'
    )
    print(f'Guardado en {args.salida}')
    for aviso in avisos:
        print(f'  Aviso: {aviso}')


if __name__ == '__main__':
    main()
