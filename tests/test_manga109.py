"""Pruebas del convertidor de Manga109 (sin depender del dataset completo)."""

import json
import tempfile
import unittest
from pathlib import Path

from evaluacion import manga109 as M


class Manga109Test(unittest.TestCase):
    def test_convierte_xml_a_estructura_openmantra(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / 'annotations').mkdir()
            (base / 'images' / 'Obra').mkdir(parents=True)
            (base / 'annotations_COO').mkdir()
            (base / 'images' / 'Obra' / '000.jpg').write_bytes(b'x')

            (base / 'annotations' / 'Obra.xml').write_text(
                """<?xml version='1.0' encoding='utf-8'?>
<book title="Obra">
  <pages>
    <page index="0" width="100" height="200">
      <frame xmin="1" ymin="2" xmax="21" ymax="42" />
      <text xmin="10" ymin="20" xmax="30" ymax="60">こんにちは</text>
    </page>
    <page index="1" width="100" height="200" />
  </pages>
</book>
""",
                encoding='utf-8',
            )
            (base / 'annotations_COO' / 'Obra.xml').write_text(
                """<?xml version='1.0' encoding='utf-8'?>
<book title="Obra">
  <pages>
    <page index="0" width="100" height="200">
      <onomatopoeia id="1" x0="50" y0="5" x1="70" y1="5" x2="70" y2="25">ドン</onomatopoeia>
    </page>
  </pages>
</book>
""",
                encoding='utf-8',
            )

            datos, avisos = M.convertir(
                anotaciones=base / 'annotations',
                imagenes=base / 'images',
                coos=base / 'annotations_COO',
            )

        self.assertEqual(len(datos), 1)
        self.assertEqual(datos[0]['book_title'], 'Obra')
        pagina = datos[0]['pages'][0]
        self.assertEqual(pagina['page_index'], 1)
        self.assertEqual(
            pagina['image_paths']['ja'], 'images/Obra/000.jpg'
        )
        self.assertEqual(pagina['text'][0]['x'], 10)
        self.assertEqual(pagina['text'][0]['y'], 20)
        self.assertEqual(pagina['text'][0]['w'], 20)
        self.assertEqual(pagina['text'][0]['h'], 40)
        self.assertEqual(pagina['text'][0]['text_ja'], 'こんにちは')
        self.assertEqual(pagina['ignorar'][0], {'x': 50, 'y': 5, 'w': 20, 'h': 20})
        # La página 1 no tiene JPG: se omite y se avisa.
        self.assertEqual(len(datos[0]['pages']), 1)
        self.assertTrue(any('sin 001.jpg' in a for a in avisos))

    def test_guardar_json_conserva_japones(self):
        with tempfile.TemporaryDirectory() as tmp:
            destino = Path(tmp) / 'annotation.json'
            M.guardar([{'book_title': 'Obra', 'pages': []}], destino)
            texto = destino.read_text(encoding='utf-8')
        self.assertIn('Obra', texto)
        self.assertEqual(json.loads(texto)[0]['book_title'], 'Obra')


if __name__ == '__main__':
    unittest.main()
