# À lancer depuis la racine du projet : streamlit run app/app.py
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

# Permet d'importer le dossier src
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import BASELINE_MODEL_PATH
from src.data import prepare_image

# Noms affichés, dans le même ordre que CLASSES dans config.py
CLASS_NAMES = ['Gliome', 'Méningiome', 'Pas de tumeur', 'Tumeur hypophysaire']


@st.cache_resource
def load_model():
    """Charge le modèle une seule fois."""
    return keras.models.load_model(BASELINE_MODEL_PATH)


st.set_page_config(page_title="Classification d'IRM cérébrales")
st.title("Classification d'IRM cérébrales")
st.warning("Démonstration académique. Ceci n'est pas un diagnostic médical.")

uploaded_file = st.file_uploader("Choisir une image IRM", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    # Conversion en RGB : gère les images en gris et les PNG transparents
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Image envoyée", width=300)

    # Le modèle attend un lot d'images, ici un lot d'une seule image
    batch = np.expand_dims(prepare_image(np.array(image)), axis=0)
    scores = load_model().predict(batch, verbose=0)[0]

    st.subheader(f"Classe prédite : {CLASS_NAMES[np.argmax(scores)]}")

    st.write("Score de chaque classe :")
    for name, score in zip(CLASS_NAMES, scores):
        st.progress(float(score), text=f"{name} : {score * 100:.2f} %")
