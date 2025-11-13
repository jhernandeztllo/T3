# Material Classifier (Cartón, Vidrio, Metal, Papel, Plástico)

Proyecto listo para:
- Entrenar un modelo con tu dataset de imágenes (estructura tipo `ImageFolder`).
- Hacer inferencia por archivo o por cámara (PC/Laptop).
- Ejecutar una **app en Streamlit** con captura de cámara en el navegador.

## 1) Estructura de carpetas esperada

```
material_classifier_app/
├─ data/
│  ├─ train/
│  │  ├─ carton/
│  │  ├─ vidrio/
│  │  ├─ metal/
│  │  ├─ papel/
│  │  └─ plastico/
│  └─ val/      (opcional, si no existe se hace split automático)
│     ├─ carton/
│     ├─ vidrio/
│     ├─ metal/
│     ├─ papel/
│     └─ plastico/
├─ models/         (aquí se guardará best.pt)
├─ src/
│  ├─ train.py
│  ├─ infer.py
│  └─ dataset.py
├─ utils/
│  └─ labels.json
├─ app_streamlit.py
├─ requirements.txt
└─ README.md
```

- Clases soportadas por defecto: `carton, vidrio, metal, papel, plastico` (puedes cambiar `utils/labels.json`).

## 2) Instalación

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

pip install -r requirements.txt
```

> Si tienes GPU NVIDIA y quieres acelerar: instala PyTorch con CUDA según https://pytorch.org/get-started/locally/

## 3) Prepara el dataset

Coloca tus imágenes en `data/train/<clase>/*.jpg` (y opcionalmente `data/val/<clase>/*.jpg`).  
Formatos comunes soportados: jpg/png/jpeg.

## 4) Entrenamiento

### Opción A: train/val automáticos (split):
```bash
python src/train.py --data_dir data/train --epochs 15 --batch_size 32 --img_size 224
```
Esta opción separa un 15% de validación automáticamente.

### Opción B: con carpeta `data/val` ya preparada:
```bash
python src/train.py --data_dir data --use_explicit_val --epochs 15 --batch_size 32 --img_size 224
```

El mejor modelo se guarda en `models/best.pt` y se muestra un reporte de precisión, matriz de confusión y f1.

## 5) Inferencia por archivo

```bash
python src/infer.py --weights models/best.pt --img path/a/una_imagen.jpg
```

## 6) App con cámara (Streamlit)

```bash
streamlit run app_streamlit.py
```
- Botón para **capturar desde cámara** o **subir imagen**.
- Muestra **clase** y **confianza** (barra).

## 7) Exportar a ONNX (opcional) y ejecutar con onnxruntime

```bash
python src/infer.py --weights models/best.pt --export_onnx models/best.onnx
python src/infer.py --onnx models/best.onnx --img path/a/una_imagen.jpg
```

## Tips de calidad de dataset
- Balancea la cantidad de imágenes por clase (ideal 500+ por clase).
- Varía fondos, iluminación y distancia.
- Evita que el **envase**/objeto esté siempre centrado igual (haz recortes variados).
- Aplica augmentations moderados (rotaciones pequeñas, flips horizontales, jitter de color).

## Soporte clases/idioma
Cambia `utils/labels.json` si quieres otros nombres de clases o agregar más.