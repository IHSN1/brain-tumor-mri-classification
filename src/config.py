from pathlib import Path

# Paramètres des images et de l'entraînement
IMG_SIZE = 150
BATCH_SIZE = 32
EPOCHS = 30
MAX_IMAGES_PER_CLASS = 1000

# Deux images sont des copies si leurs empreintes ont au plus 16 bits différents.
# Seuil prudent : il retire les copies, et aussi quelques coupes voisines très proches.
MAX_DIFFERENCES = 16

# L'ordre des classes correspond aux sorties du modèle
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']
# Noms affichés sur les graphiques, dans le même ordre
CLASS_NAMES = ['Gliome', 'Méningiome', 'Pas de tumeur', 'Tumeur hypophysaire']

# Chemins construits depuis la racine du projet
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / 'data'
TRAIN_DIR = DATA_DIR / 'Training'
TEST_DIR = DATA_DIR / 'Testing'
SPLIT_PATH = DATA_DIR / 'split.csv'
MODELS_DIR = ROOT_DIR / 'models'
RESULTS_DIR = ROOT_DIR / 'results'

# Modèle de référence : ne jamais l'écraser
BASELINE_MODEL_PATH = MODELS_DIR / 'baseline_cnn.keras'
# Modèle produit par train.py
NEW_MODEL_PATH = MODELS_DIR / 'new_cnn.keras'
