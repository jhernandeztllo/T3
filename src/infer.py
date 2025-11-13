import argparse, json, os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

def load_labels():
    with open(os.path.join("utils","labels.json"), "r", encoding="utf-8") as f:
        return json.load(f)["classes"]

def build_model(num_classes: int):
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

def get_transform(img_size: int = 224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def predict_pil(img: Image.Image, weights_path: str = None, onnx_path: str = None):
    classes = load_labels()

    if onnx_path is not None:
        import onnxruntime as ort
        tfm = get_transform(224)
        x = tfm(img).unsqueeze(0).numpy()
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        ort_outs = sess.run(None, {"input": x})
        logits = ort_outs[0]
        probs = softmax(logits[0])
        idx = int(np.argmax(probs))
        return classes[idx], float(probs[idx]), probs.tolist()

    assert weights_path is not None, "Debes pasar --weights o --onnx"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device)
    classes_ckpt = ckpt.get("classes", classes)
    img_size = ckpt.get("img_size", 224)
    model = build_model(num_classes=len(classes_ckpt))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    x = tfm(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        idx = int(np.argmax(probs))
    return classes_ckpt[idx], float(probs[idx]), probs.tolist()

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=None, help="ruta a models/best.pt")
    parser.add_argument("--onnx", type=str, default=None, help="ruta a models/best.onnx")
    parser.add_argument("--img", type=str, required=True)
    parser.add_argument("--export_onnx", type=str, default=None, help="ruta de salida para exportar onnx")
    args = parser.parse_args()

    if args.export_onnx:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        classes = load_labels()
        model = build_model(num_classes=len(classes)).to(device)
        ckpt = torch.load(args.weights, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        dummy = torch.randn(1,3,ckpt.get("img_size",224),ckpt.get("img_size",224), device=device)
        torch.onnx.export(
            model, dummy, args.export_onnx, input_names=["input"], output_names=["logits"],
            opset_version=17, dynamic_axes={"input":{0:"batch"}, "logits":{0:"batch"}}
        )
        print(f"Exportado ONNX a {args.export_onnx}")
        return

    img = Image.open(args.img).convert("RGB")
    label, conf, probs = predict_pil(img, weights_path=args.weights, onnx_path=args.onnx)
    print(f"Predicción: {label} ({conf*100:.2f}%)")

    import numpy as np
    classes = load_labels()
    order = np.argsort(probs)[::-1]
    print("Top:")
    for i in order[:5]:
        print(f"  {classes[i]}: {probs[i]*100:.2f}%")

if __name__ == "__main__":
    main()