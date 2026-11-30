# Datos de terceros incluidos

Esta carpeta contiene material que **no fue creado por el equipo de PanelClean**. Incluye dos datasets de manga de terceros: **OpenMantra**, que sí se distribuye con el repositorio, y **Manga109**, que se mantiene solo en local y está excluido de Git por sus condiciones de uso. Las licencias son distintas de la del resto del proyecto.

## `open-mantra/`: OpenMantra dataset

| | |
|---|---|
| Origen | <https://github.com/mantra-inc/open-mantra-dataset> (rama `main`), publicado en GitHub por `mantra-inc` |
| Artículo | R. Hinami, S. Ishiwatari, K. Yasuda y Y. Matsui, «Towards Fully Automated Manga Translation», AAAI 2021. [arXiv:2012.14271](https://arxiv.org/abs/2012.14271) |
| Licencia | Creative Commons Atribución-NoComercial 4.0 Internacional (CC BY-NC 4.0). Texto completo en [`open-mantra/LICENSE.md`](open-mantra/LICENSE.md) |
| Obras | Cinco series de manga japonés. El repositorio original no nombra a los autores de cada obra; los derechos de las imágenes pertenecen a sus titulares originales |
| Cambios | Ninguno. Los archivos se copiaron tal como vienen en el ZIP de la rama `main`; solo se cambió la carpeta donde están (de `open-mantra-dataset-main/` a `datasets/open-mantra/`) |

### Contenido

- `images/<obra>/ja/*.jpg`: 214 páginas en japonés.
- `annotation.json`: por cada página, los rectángulos (`x`, `y`, `w`, `h`) de 1592 bloques de texto, con su texto en japonés, inglés y chino, y los rectángulos de 1069 viñetas (`frame`).
- `README.md` y `LICENSE.md`: documentos originales del dataset, sin modificar.

| Obra (carpeta) | Páginas | Bloques de texto |
|---|---:|---:|
| `tojime_no_siora` | 46 | 334 |
| `balloon_dream` | 38 | 314 |
| `tencho_isoro` | 40 | 311 |
| `boureisougi` | 36 | 274 |
| `rasetugari` | 54 | 359 |

### Uso en PanelClean

La evaluación (`evaluacion/`) lo usa para entrenar el detector de texto y medirlo, para medir el tiempo por página, como fuente de las frases japonesas de los pares sintéticos y para etiquetar a mano el fondo de regiones reales. Para medir sin sobreajustar, las páginas de una misma obra quedan todas en el mismo conjunto; la obra `tencho_isoro` no se usa para entrenar (ver [`evaluacion/README.md`](../evaluacion/README.md)). Las capturas del manual con páginas reales también son de aquí; en algunas, PanelClean borró el texto.

El uso es académico (curso TEL-328, UTFSM). La licencia no permite usar este material con fines comerciales.

## `Manga109_released_2026_05_21/`: Manga109 (solo local)

| | |
|---|---|
| Origen | Manga109, versión 2026_05_21. Condiciones completas en [`Manga109_released_2026_05_21/readme.txt`](Manga109_released_2026_05_21/readme.txt) |
| Uso en PanelClean | Entrenamiento y evaluación del detector YOLO; 600 páginas de entrenamiento y 117 de validación, más ejemplos sintéticos derivados |
| Licencia / condiciones | **Uso académico y no comercial**. No se puede transferir a terceros. No se incluye en el repositorio ni se sube a uno público |
| Derivados | `datasets/yolo_manga/`, `annotation.json`, `candidatos_manga109.*` y `candidatos_sinteticos_dificiles.*` quedan fuera de Git. El único artefacto derivado incluido es `panelclean/modelo_texto_yolo.onnx`, para uso académico y no comercial |

Si se muestran imágenes de Manga109 en un trabajo académico, hay que indicar «courtesy of [Author]» y reconocer el uso de Manga109. Además se debe citar el trabajo relacionado:

```bibtex
@inproceedings{baek2026mangav26,
  title     = {{Manga109-v2026: Revisiting Manga109 Annotations for Modern Manga Understanding}},
  author    = {Baek, Jeonghun and Miyai, Atsuyuki and Onohara, Shota and Ikuta, Hikaru and Aizawa, Kiyoharu},
  booktitle = {ICML Workshop},
  year      = {2026},
}

@article{multimedia_aizawa_2020,
  author  = {Kiyoharu Aizawa and Azuma Fujimoto and Atsushi Otsubo and Toru Ogawa and Yusuke Matsui and Koki Tsubota and Hikaru Ikuta},
  title   = {Building a Manga Dataset ``Manga109'' with Annotations for Multimedia Applications},
  journal = {IEEE MultiMedia},
  volume  = {27},
  number  = {2},
  pages   = {8--18},
  doi     = {10.1109/mmul.2020.2987895},
  year    = {2020}
}
```

Manga109 contiene obras de hace unos 40 años; algunas imágenes pueden resultar inapropiadas según estándares actuales. Por eso no se redistribuye.

### Otras páginas usadas, que no están en el repositorio

El detector también se entrenó con 30 páginas de una serie comercial en español, marcadas por el equipo. **Esas imágenes no se distribuyen ni se necesitan para usar PanelClean o para reentrenar**: en el repositorio solo hay coordenadas de rectángulos (`evaluacion/cajas_texto.json`), medidas numéricas de cada bloque, como el grosor del trazo o cuánto papel lo rodea (`evaluacion/candidatos_propios.csv`), y el modelo entrenado, que son umbrales sobre esas medidas. Con nada de eso se puede reconstruir una página.

### Cita

Si se usa este dataset, la licencia exige atribución y sus autores piden citar:

```bibtex
@article{hinami_aaai_2021,
    author={Ryota Hinami and Shonosuke Ishiwatari and Kazuhiko Yasuda and Yusuke Matsui},
    title={Towards Fully Automated Manga Translation},
    booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
    year={2021}
}
```
