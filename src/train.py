import argparse, json, os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from dataset import make_datasets

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def build_model(num_classes: int):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for imgs, labels in tqdm(loader, desc="Train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        if scaler:
            with torch.cuda.amp.autocast():
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    return running_loss/total, correct/total

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds, all_labels = [], []
    for imgs, labels in tqdm(loader, desc="Val  ", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return running_loss/total, correct/total, np.array(all_preds), np.array(all_labels)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/train", help="Ruta data. Si --use_explicit_val, apuntar a 'data'")
    parser.add_argument("--use_explicit_val", action="store_true", help="Usar data/val para validación")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val_split", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=4, help="early stopping")
    args = parser.parse_args()

    with open(os.path.join("utils", "labels.json"), "r", encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    num_classes = len(classes)

    device = get_device()
    print(f"Device: {device}")

    train_ds, val_ds = make_datasets(
        root=args.data_dir if not args.use_explicit_val else args.data_dir,
        img_size=args.img_size,
        use_explicit_val=args.use_explicit_val,
        val_split=args.val_split
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = build_model(num_classes).to(device)

    # conteo rápido de clases
    class_counts = np.zeros(num_classes, dtype=np.int64)
    if hasattr(train_ds, "dataset") and hasattr(train_ds.dataset, "targets"):
        for t in train_ds.indices:
            class_counts[train_ds.dataset.targets[t]] += 1
    elif hasattr(train_ds, "targets"):
        for t in train_ds.targets:
            class_counts[t] += 1
    else:
        for _, labels in train_loader:
            for l in labels.numpy():
                class_counts[l] += 1

    class_counts[class_counts == 0] = 1
    class_weights = (class_counts.sum() / (num_classes * class_counts))
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_acc = 0.0
    best_path = os.path.join("models", "best.pt")
    os.makedirs("models", exist_ok=True)
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        va_loss, va_acc, y_pred, y_true = evaluate(model, val_loader, criterion, device)

        print(f"Train: loss={tr_loss:.4f}, acc={tr_acc:.4f} | Val: loss={va_loss:.4f}, acc={va_acc:.4f}")
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({
                "model_state": model.state_dict(),
                "classes": classes,
                "img_size": args.img_size
            }, best_path)
            print(f"✔ Guardado mejor modelo en {best_path} (acc={best_acc:.4f})")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print("Early stopping activado.")
                break

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    _, _, y_pred, y_true = evaluate(model, val_loader, criterion, device)

    print("\n=== Classification Report ===")
    print(classification_report=y_true, y_pred=y_pred, target_names=classes, digits=4))
    print("=== Confusion Matrix ===")
    print(confusion_matrix(y_true, y_pred))
    print(f"Mejor accuracy val: {best_acc:.4f}")

if __name__ == "__main__":
    main()