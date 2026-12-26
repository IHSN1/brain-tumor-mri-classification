# À lancer depuis la racine du projet : python -m src.clean_data
import csv
import random
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import (CLASSES, MAX_DIFFERENCES, RESULTS_DIR,
                        ROOT_DIR, SPLIT_PATH, TEST_DIR, TRAIN_DIR)

SPLITS = ['train', 'val', 'test', 'excluded']
BLOCK_SIZE = 500


def list_images():
    """Liste les chemins relatifs des images, dans l'ordre alphabétique."""
    paths = []
    for folder in [TRAIN_DIR, TEST_DIR]:
        for class_name in CLASSES:
            for path in (folder / class_name).iterdir():
                if path.suffix.lower() in ('.png', '.jpg', '.jpeg'):
                    paths.append(path.relative_to(ROOT_DIR).as_posix())
    return sorted(paths)


def compute_hash(path):
    """Calcule l'empreinte dHash : 256 bits rangés dans 4 entiers de 64 bits."""
    img = cv2.imread(str(ROOT_DIR / path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"Erreur : image illisible : {path}")
    img = cv2.resize(img, (17, 16), interpolation=cv2.INTER_AREA)
    # Vrai si le pixel est plus clair que son voisin de gauche
    bits = img[:, 1:] > img[:, :-1]
    return np.packbits(bits).view(np.uint64)


def find_copies(hashes_a, hashes_b):
    """Renvoie les paires (i, j) dont les empreintes sont assez proches."""
    pairs = []
    # Calcul par blocs pour limiter la mémoire utilisée
    for start in range(0, len(hashes_a), BLOCK_SIZE):
        block = hashes_a[start:start + BLOCK_SIZE]
        # XOR met à 1 les bits différents, puis on les compte
        xor = block[:, None, :] ^ hashes_b[None, :, :]
        distances = np.bitwise_count(xor).sum(axis=2)
        for i, j in np.argwhere(distances <= MAX_DIFFERENCES):
            pairs.append((start + int(i), int(j)))
    return pairs


def make_groups(num_images, pairs):
    """Donne un numéro de groupe à chaque image (A = B et B = C : même groupe)."""
    neighbors = [[] for _ in range(num_images)]
    for i, j in pairs:
        neighbors[i].append(j)
        neighbors[j].append(i)

    groups = [-1] * num_images
    group = 0
    for first in range(num_images):
        if groups[first] != -1:
            continue
        # Parcourt toutes les images reliées à la première
        groups[first] = group
        to_visit = [first]
        while to_visit:
            for neighbor in neighbors[to_visit.pop()]:
                if groups[neighbor] == -1:
                    groups[neighbor] = group
                    to_visit.append(neighbor)
        group += 1
    return groups


def get_members(groups):
    """Renvoie la liste des images de chaque groupe."""
    members = [[] for _ in range(max(groups) + 1)]
    for i, group in enumerate(groups):
        members[group].append(i)
    return members


def check_classes(paths, labels, members):
    """Arrête le programme si un groupe contient plusieurs classes."""
    mixed = [m for m in members if len({labels[i] for i in m}) > 1]
    if mixed:
        print(f"Erreur : {len(mixed)} groupe(s) mélangent plusieurs classes :")
        for m in mixed:
            print("\n".join(f"  {paths[i]}" for i in m) + "\n")
        sys.exit("Arrêt : aucun fichier n'a été créé.")


def make_splits(paths, labels, members):
    """Garde une image par groupe et répartit les images gardées."""
    splits = ['excluded'] * len(paths)
    train_images = []
    for m in members:
        test_images = [i for i in m if paths[i].startswith('data/Testing/')]
        if test_images:
            splits[test_images[0]] = 'test'
        else:
            train_images.append(m[0])

    train, val = train_test_split(
        train_images, test_size=0.15, random_state=42,
        stratify=[labels[i] for i in train_images]
    )
    for i in train:
        splits[i] = 'train'
    for i in val:
        splits[i] = 'val'
    return splits


def check_splits(hashes, splits):
    """Vérifie qu'il n'y a aucune copie entre train, val et test."""
    splits = np.array(splits)
    ok = True
    for a, b in [('test', 'train'), ('test', 'val'), ('val', 'train')]:
        count = len(find_copies(hashes[splits == a], hashes[splits == b]))
        print(f"Copies entre {a} et {b} : {count}")
        if count > 0:
            ok = False
    return ok


def save_csv(path, header, rows):
    """Enregistre un tableau au format CSV."""
    with open(path, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def count_images(labels, splits):
    """Compte les images par classe et par split, avec les totaux."""
    rows = []
    for class_name in CLASSES:
        counts = [sum(l == class_name and s == split
                      for l, s in zip(labels, splits)) for split in SPLITS]
        rows.append([class_name] + counts + [sum(counts)])
    rows.append(['total'] + [sum(row[k] for row in rows)
                             for k in range(1, len(SPLITS) + 2)])
    return rows


def plot_examples(paths, groups, pairs, num_examples=6):
    """Affiche des paires de copies dont les pixels ne sont pas identiques."""
    pairs = pairs.copy()
    random.Random(42).shuffle(pairs)

    fig, axes = plt.subplots(2, num_examples, figsize=(18, 7))
    used_groups = []
    for i, j in pairs:
        if len(used_groups) == num_examples:
            break
        img_a = cv2.imread(str(ROOT_DIR / paths[i]))
        img_b = cv2.imread(str(ROOT_DIR / paths[j]))
        # Une seule paire par groupe, sans les fichiers identiques
        if groups[i] in used_groups or np.array_equal(img_a, img_b):
            continue
        column = len(used_groups)
        for row, (img, path) in enumerate([(img_a, paths[i]), (img_b, paths[j])]):
            axes[row, column].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            # Affiche le chemin sur deux lignes, sans "data/"
            title = path.replace('data/', '')
            axes[row, column].set_title(title.replace('/Te', '/\nTe').replace('/Tr', '/\nTr'),
                                        fontsize=9)
        used_groups.append(groups[i])

    for ax in axes.flat:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'duplicate_examples.png', dpi=150)
    plt.close()


def main():
    paths = list_images()
    # La classe est le nom du dossier
    labels = [path.split('/')[2] for path in paths]
    print(f"Images trouvées : {len(paths)}")

    hashes = np.array([compute_hash(path) for path in paths])
    # Garde chaque paire une seule fois
    pairs = [(i, j) for i, j in find_copies(hashes, hashes) if i < j]
    groups = make_groups(len(paths), pairs)
    members = get_members(groups)
    check_classes(paths, labels, members)

    splits = make_splits(paths, labels, members)
    if not check_splits(hashes, splits):
        sys.exit("Erreur : des copies existent entre les splits.")
    print("Vérification réussie : aucune copie entre train, val et test.")

    RESULTS_DIR.mkdir(exist_ok=True)
    save_csv(SPLIT_PATH, ['path', 'label', 'split', 'group'],
             zip(paths, labels, splits, groups))
    table = count_images(labels, splits)
    header = ['label'] + SPLITS + ['total']
    save_csv(RESULTS_DIR / 'data_cleaning.csv', header, table)
    plot_examples(paths, groups, pairs)

    print(f"Groupes avec copies : {sum(len(m) > 1 for m in members)}")
    print(f"Copies exclues : {splits.count('excluded')}\n")
    for row in [header] + table:
        print("".join(f"{str(value):>12}" for value in row))


if __name__ == '__main__':
    main()
