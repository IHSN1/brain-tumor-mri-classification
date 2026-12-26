from pathlib import Path

# Paramètres des images et de l'entraînement
IMG_SIZE = 150
BATCH_SIZE = 32
EPOCHS = 30
MAX_IMAGES_PER_CLASS = 1000

# L'ordre des classes correspond aux sorties du modèle
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']

# Chemins construits depuis la racine du projet
ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT_DIR / 'data' / 'Training'
MODELS_DIR = ROOT_DIR / 'models'
RESULTS_DIR = ROOT_DIR / 'results'

# Modèle de référence : ne jamais l'écraser
BASELINE_MODEL_PATH = MODELS_DIR / 'baseline_cnn.keras'
# Modèle produit par train.py
NEW_MODEL_PATH = MODELS_DIR / 'new_cnn.keras'
