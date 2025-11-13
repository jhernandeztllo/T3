import os
from torchvision import datasets, transforms
from sklearn.model_selection import StratifiedShuffleSplit
import numpy as np
from torch.utils.data import Subset

def get_transforms(img_size: int = 224):
    train_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    val_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_tfms, val_tfms

def make_datasets(root: str, img_size: int = 224, use_explicit_val: bool = False, val_split: float = 0.15):
    train_tfms, val_tfms = get_transforms(img_size)

    if use_explicit_val:
        train_dir = os.path.join(root, "train")
        val_dir = os.path.join(root, "val")
        train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
        val_ds   = datasets.ImageFolder(val_dir,   transform=val_tfms)
    else:
        full_ds = datasets.ImageFolder(root, transform=train_tfms)

        targets = np.array(full_ds.targets)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=42)
        train_idx, val_idx = next(sss.split(np.zeros(len(targets)), targets))

        train_ds = Subset(full_ds, train_idx)

        full_val = datasets.ImageFolder(root, transform=val_tfms)
        val_ds = Subset(full_val, val_idx)

        train_ds.classes = full_ds.classes
        train_ds.class_to_idx = full_ds.class_to_idx
        val_ds.classes = full_val.classes
        val_ds.class_to_idx = full_val.class_to_idx

    return train_ds, val_ds