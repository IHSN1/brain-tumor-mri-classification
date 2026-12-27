import csv
import os

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import (CLASSES, IMG_SIZE, MAX_IMAGES_PER_CLASS, ROOT_DIR,
                        SPLIT_PATH)


def prepare_image(img):
    """Redimensionne une image RGB et ramène ses pixels entre 0 et 1."""
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img.astype('float32') / 255.0


def load_image(path):
    """Lit une image et la prépare. Renvoie None si elle est illisible."""
    img = cv2.imread(str(path))
    if img is None:
        return None
    # OpenCV lit les images en BGR
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return prepare_image(img)


def load_data(data_dir):
    """Charge les images et leurs labels (un dossier par classe)."""
    images = []
    labels = []

    for class_idx, class_name in enumerate(CLASSES):
        class_path = os.path.join(data_dir, class_name)
        if not os.path.exists(class_path):
            print(f"Attention : dossier introuvable : {class_path}")
            continue

        img_files = [f for f in os.listdir(class_path)
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        loaded = 0
        for img_name in img_files[:MAX_IMAGES_PER_CLASS]:
            img = load_image(os.path.join(class_path, img_name))
            if img is not None:
                images.append(img)
                labels.append(class_idx)
                loaded += 1
        print(f"{class_name} : {loaded} images chargées")

    return np.array(images), np.array(labels)


def load_split(split):
    """Charge les images, labels et chemins d'un groupe : train, val ou test."""
    if split not in ('train', 'val', 'test'):
        raise ValueError(f"Groupe inconnu : {split}")

    images = []
    labels = []
    paths = []
    with open(SPLIT_PATH, newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            if row['split'] != split:
                continue
            img = load_image(ROOT_DIR / row['path'])
            if img is None:
                raise ValueError(f"Image illisible : {row['path']}")
            images.append(img)
            labels.append(CLASSES.index(row['label']))
            paths.append(row['path'])

    return np.array(images), np.array(labels), paths


def split_data(X, y):
    """Sépare les données : 64 % train, 16 % validation, 20 % test."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
