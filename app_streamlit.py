import streamlit as st
import torch, os
from torchvision import models, transforms
import torch.nn as nn
from PIL import Image
import numpy as np

st.set_page_config(page_title="Clasificador de Materiales", page_icon="🧪", layout="centered")

@st.cache_resource
def load_model(weights_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device)
    classes = ckpt.get("classes")
    img_size = ckpt.get("img_size", 224)

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return model, classes, device, tfm

def predict_image(img: Image.Image, model, tfm, device, classes):
    x = tfm(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    idx = int(np.argmax(probs))
    return classes[idx], float(probs[idx]), probs

st.title("🧪 Clasificador de Materiales")
st.caption("Cartón · Vidrio · Metal · Papel · Plástico")

weights_default = "models/best.pt"
if not os.path.exists(weights_default):
    st.warning("No se encontró `models/best.pt`. Entrena el modelo primero desde `src/train.py`.")
else:
    model, classes, device, tfm = load_model(weights_default)

    tab1, tab2 = st.tabs(["📷 Cámara", "📤 Subir imagen"])

    with tab1:
        st.write("Usa tu cámara para capturar el objeto.")
        cam_img = st.camera_input("Capturar imagen", help="Toma una foto del objeto a clasificar.")
        if cam_img is not None:
            img = Image.open(cam_img).convert("RGB")
            pred, conf, probs = predict_image(img, model, tfm, device, classes)
            st.subheader(f"Predicción: **{pred}** ({conf*100:.1f}%)")
            st.bar_chart({ "confianza": {c: float(p) for c, p in zip(classes, probs)}})

    with tab2:
        up = st.file_uploader("Sube una imagen", type=["jpg","jpeg","png"])
        if up is not None:
            img = Image.open(up).convert("RGB")
            st.image(img, caption="Imagen subida", use_column_width=True)
            pred, conf, probs = predict_image(img, model, tfm, device, classes)
            st.subheader(f"Predicción: **{pred}** ({conf*100:.1f}%)")
            st.bar_chart({ "confianza": {c: float(p) for c, p in zip(classes, probs)}})

st.markdown('''
---
**Sugerencias:** ilumina bien el objeto, evita fondos muy recargados, y prueba distintas distancias.
''')