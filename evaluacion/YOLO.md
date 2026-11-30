# Detector YOLO: estado actual y reproducción

Este documento describe el detector que hoy usa PanelClean, cómo se entrenó y cómo volver al detector clásico. El README general está en [`../README.md`](../README.md).

## 1. Qué está activo

- **Modelo**: YOLOv8n, una clase (`text`).
- **Peso en la app**: `panelclean/modelo_texto_yolo.onnx`, exportado con `imgsz=960` e incluido en el fork para que la aplicación detecte texto nada más abrirse. No se incluyen las imágenes de Manga109 ni sus JSON derivados; el uso del peso es académico y no comercial.
- **Carga**: `panelclean/yolo.py` usa `onnxruntime` con `DmlExecutionProvider` en Windows (RX 7600) y cae a CPU si no hay DirectML.
- **Tamaño de entrada**: `TAMANO = 960` en `panelclean/yolo.py`; debe coincidir con el `imgsz` usado al exportar.
- **Respaldo**: si YOLO no propone ninguna región, `app.py` vuelve al detector clásico (`puntuar_candidatos`).

El bosque clásico sigue en `panelclean/modelo_texto.yml`. No se usa mientras exista `modelo_texto_yolo.onnx`.

## 2. Dataset

Ruta: `datasets/yolo_manga/`

| Archivo | Contenido |
|---|---|
| `data.yaml` | Dataset original: 600 imágenes de entrenamiento y 117 de validación |
| `data_finetune.yaml` | Dataset del fine-tune: 1050 entrenamiento (600 reales + 450 sintéticas) y 117 validación |
| `train.txt`, `train_finetune.txt`, `val.txt` | Listas de imágenes |
| `images/`, `labels/` | Imágenes y etiquetas YOLO (`clase x_center y_center w h`, normalizado) |

Las 450 imágenes sintéticas son variantes difíciles: blanco sobre negro, texto minúsculo, dibujo/trama, borde blanco, guiones y curvas, cajas, estrellas y negativos sin texto. Se generan localmente; **no se publican**.

## 3. Entrenamiento

El entrenamiento se hace en un entorno separado, por ejemplo `C:\yolo_win`, con PyTorch/ROCm para Windows. En este equipo se usaron los wheels de `gfx110X-dgpu`.

### Fine-tune aplicado

```powershell
C:\yolo_win\Scripts\Activate.ps1
python C:\Users\patro\AppData\Local\Temp\opencode\yolo_gpu_win.py `
  --weights C:\PanelClean\runs\detect\yolo_manga_gpu\weights\best.pt `
  --data C:\PanelClean\datasets\yolo_manga\data_finetune.yaml `
  --epochs 10 `
  --imgsz 960 `
  --batch 4 `
  --name yolo_manga_ft960
```

Resultado (`runs/detect/yolo_manga_ft960/results.csv`, época 10):

| Métrica | Valor |
|---|---:|
| Precisión | 0.952 |
| Recall | 0.912 |
| mAP50 | 0.956 |
| mAP50-95 | 0.767 |

## 4. Exportar e instalar el modelo

```powershell
python -c "import os, torch; os.environ['TORCH_BLAS_PREFER_HIPBLASLT']='0'; torch.backends.cudnn.enabled=False; from ultralytics import YOLO; YOLO(r'C:\PanelClean\runs\detect\yolo_manga_ft960\weights\best.pt').export(format='onnx', imgsz=960, simplify=True)"

copy C:\PanelClean\runs\detect\yolo_manga_ft960\weights\best.onnx C:\PanelClean\panelclean\modelo_texto_yolo.onnx
```

Si el modelo se exporta a otro tamaño, cambiar `TAMANO` en `panelclean/yolo.py`.

En ROCm/Windows hubo que aplicar dos workarounds para el entrenamiento:

- desactivar MIOpen para BatchNorm con `torch.backends.cudnn.enabled = False`;
- copiar `TensileLibrary_lazy_gfx1100.dat` como `TensileLibrary_lazy_gfx1102.dat` en la carpeta `hipblaslt\library` del entorno.

Los avisos `HIPBLAS_STATUS_NOT_SUPPORTED ... recover by calling cublas` son inofensivos.

## 5. Evaluación

En las 10 páginas de `imagenes_dificiles/`, comparando con todas las cajas anotadas de esas páginas y exigiendo al menos 50 % de cobertura:

```text
178 cajas anotadas
156 cubiertas por YOLO
```

Las imágenes con cajas dibujadas están en `imagenes_dificiles/resultados_yolo_v2/`:

- verde: anotación cubierta;
- rojo: anotación no cubierta;
- cian: predicción de YOLO con su confianza.

Quedan sobre todo letras pequeñas separadas del bloque, algo de texto sobre dibujo y algunos caracteres blancos sobre negro.

## 6. Volver al detector clásico

```powershell
ren C:\PanelClean\panelclean\modelo_texto_yolo.onnx modelo_texto_yolo.off
```

Y, si se había cambiado, dejar `TAMANO = 640` en `panelclean/yolo.py`. La app caerá al detector clásico automáticamente.

## 7. Limitaciones

- El dataset real de YOLO cubre 20 libros de entrenamiento y 4 de validación, no los 109 de Manga109.
- No se han tocado las cachés del detector clásico.
- El tileo está implementado en `yolo.py` pero desactivado (`TILEO = False`): con este modelo empeoró la cobertura (131 frente a 156).
- La limpieza sigue siendo la de `vision.py`. El fondo `Estructurado` usa `Relleno por textura`; `Complejo / revisar` no se limpia automáticamente.
