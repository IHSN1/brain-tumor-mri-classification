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

# Position des 4 sens dans les empreintes de chaque image
NORMAL, MIRROR, UPSIDE_DOWN, ROTATED = 0, 1, 2, 3


def list_images():
    """Liste les chemins relatifs des images, dans l'ordre alphabétique."""
    paths = []
    for folder in [TRAIN_DIR, TEST_DIR]:
        for class_name in CLASSES:
            for path in (folder / class_name).iterdir():
                if path.suffix.lower() in ('.png', '.jpg', '.jpeg'):
                    paths.append(path.relative_to(ROOT_DIR).as_posix())
    return sorted(paths)


def compute_hash(img):
    """Calcule l'empreinte dHash : 256 bits rangés dans 4 entiers de 64 bits."""
    img = cv2.resize(img, (17, 16), interpolation=cv2.INTER_AREA)
    # Vrai si le pixel est plus clair que son voisin de gauche
    bits = img[:, 1:] > img[:, :-1]
    return np.packbits(bits).view(np.uint64)


def compute_hashes(path):
    """Calcule les empreintes d'une image dans les 4 sens."""
    img = cv2.imread(str(ROOT_DIR / path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"Erreur : image illisible : {path}")
    # Même ordre que NORMAL, MIRROR, UPSIDE_DOWN, ROTATED
    versions = [img, cv2.flip(img, 1), cv2.flip(img, 0), cv2.flip(img, -1)]
    return [compute_hash(version) for version in versions]


def find_copies(hashes_a, hashes_b):
    """Compare l'empreinte normale de A avec les 4 empreintes de B.

    Renvoie les copies sous la forme (i, j, sens).
    """
    copies = []
    # Calcul par blocs pour limiter la mémoire utilisée
    for start in range(0, len(hashes_a), BLOCK_SIZE):
        block = hashes_a[start:start + BLOCK_SIZE, NORMAL]
        for direction in [NORMAL, MIRROR, UPSIDE_DOWN, ROTATED]:
            # XOR met à 1 les bits différents, puis on les compte
            xor = block[:, None, :] ^ hashes_b[None, :, direction]
            distances = np.bitwise_count(xor).sum(axis=2)
            for i, j in np.argwhere(distances <= MAX_DIFFERENCES):
                copies.append((start + int(i), int(j), direction))
    return copies


def make_groups(num_images, copies):
    """Donne un numéro de groupe à chaque image (A = B et B = C : même groupe)."""
    neighbors = [[] for _ in range(num_images)]
    for i, j, direction in copies:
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


def find_conflicts(labels, members):
    """Renvoie les images des groupes qui mélangent plusieurs classes."""
    conflicts = []
    for m in members:
        if len({labels[i] for i in m}) > 1:
            conflicts.extend(m)
    return conflicts


def make_splits(paths, labels, members, conflicts):
    """Garde une image par groupe et répartit les images gardées."""
    splits = ['excluded'] * len(paths)
    train_images = []
    for m in members:
        # Classe incertaine : tout le groupe reste exclu
        if m[0] in conflicts:
            continue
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
    """Vérifie dans les 4 sens qu'il n'y a aucune copie entre train, val et test."""
    splits = np.array(splits)
    ok = True
    for a, b in [('test', 'train'), ('test', 'val'), ('val', 'train')]:
        hashes_a, hashes_b = hashes[splits == a], hashes[splits == b]
        count = len(find_copies(hashes_a, hashes_b)) + len(find_copies(hashes_b, hashes_a))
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


def choose_examples(paths, labels, groups, copies, conflicts, direction, num_examples=3):
    """Choisit des paires de copies de tumeurs, une seule par groupe."""
    same_direction = {(i, j) for i, j, d in copies if d == NORMAL}
    candidates = [(i, j) for i, j, d in copies if d == direction]
    random.Random(42).shuffle(candidates)

    examples = []
    used_groups = []
    for i, j in candidates:
        if len(examples) == num_examples:
            break
        if labels[i] == 'notumor' or i in conflicts or groups[i] in used_groups:
            continue
        # Une image presque symétrique n'est pas un bon exemple de miroir
        if direction != NORMAL and (i, j) in same_direction:
            continue
        # Ignore les fichiers exactement identiques
        if np.array_equal(cv2.imread(str(ROOT_DIR / paths[i])),
                          cv2.imread(str(ROOT_DIR / paths[j]))):
            continue
        examples.append((i, j))
        used_groups.append(groups[i])
    return examples


def plot_examples(paths, same_examples, mirror_examples):
    """Affiche les paires de copies, l'une au-dessus de l'autre."""
    examples = [("Même sens", pair) for pair in same_examples]
    examples += [("Miroir", pair) for pair in mirror_examples]

    fig, axes = plt.subplots(2, len(examples), figsize=(18, 9))
    for column, (name, pair) in enumerate(examples):
        for row, i in enumerate(pair):
            img = cv2.imread(str(ROOT_DIR / paths[i]))
            # Affiche le type de copie, le dossier et le nom du fichier
            data, folder, label, filename = paths[i].split('/')
            axes[row, column].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[row, column].set_title(f"{name}\n{folder}/{label}\n{filename}", fontsize=9)
            axes[row, column].axis('off')

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'duplicate_examples.png', dpi=150)
    plt.close()


def main():
    paths = list_images()
    # La classe est le nom du dossier
    labels = [path.split('/')[2] for path in paths]
    print(f"Images trouvées : {len(paths)}")

    hashes = np.array([compute_hashes(path) for path in paths])
    # Garde chaque paire une seule fois, avec le plus petit indice en premier
    copies = sorted({(min(i, j), max(i, j), direction)
                     for i, j, direction in find_copies(hashes, hashes) if i != j})
    groups = make_groups(len(paths), copies)
    members = get_members(groups)

    conflicts = find_conflicts(labels, members)
    print(f"Images exclues car leur classe est incertaine : {len(conflicts)}")
    for i in conflicts:
        print(f"  groupe {groups[i]} : {paths[i]}")

    splits = make_splits(paths, labels, members, conflicts)
    if not check_splits(hashes, splits):
        sys.exit("Erreur : des copies existent entre les splits.")
    print("Vérification réussie : aucune copie entre train, val et test.")

    RESULTS_DIR.mkdir(exist_ok=True)
    save_csv(SPLIT_PATH, ['path', 'label', 'split', 'group'],
             zip(paths, labels, splits, groups))
    save_csv(RESULTS_DIR / 'conflicting_labels.csv', ['path', 'label', 'group'],
             [(paths[i], labels[i], groups[i]) for i in conflicts])
    table = count_images(labels, splits)
    header = ['label'] + SPLITS + ['total']
    save_csv(RESULTS_DIR / 'data_cleaning.csv', header, table)

    same_examples = choose_examples(paths, labels, groups, copies, conflicts, NORMAL)
    mirror_examples = choose_examples(paths, labels, groups, copies, conflicts, MIRROR)
    plot_examples(paths, same_examples, mirror_examples)

    print(f"Groupes avec copies : {sum(len(m) > 1 for m in members)}")
    print(f"Copies exclues : {splits.count('excluded') - len(conflicts)}")
    print(f"Total des images exclues : {splits.count('excluded')}\n")
    for row in [header] + table:
        print("".join(f"{str(value):>12}" for value in row))


if __name__ == '__main__':
    main()
