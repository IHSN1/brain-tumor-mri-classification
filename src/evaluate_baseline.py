# À lancer depuis la racine du projet : python -m src.evaluate_baseline
import json

import numpy as np
from tensorflow import keras

from src.config import BASELINE_MODEL_PATH, CLASS_NAMES, RESULTS_DIR
from src.data import load_split
from src.evaluate import (evaluate_model, plot_confident_errors,
                          plot_confusion_matrix)

OUTPUT_DIR = RESULTS_DIR / 'baseline'


def main():
    model = keras.models.load_model(BASELINE_MODEL_PATH)
    images, labels, paths = load_split('test')

    metrics, scores = evaluate_model(model, images, labels, return_details=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / 'metrics.json', 'w', encoding='utf-8') as file:
        json.dump(metrics, file, indent=2)

    y_pred = np.argmax(scores, axis=1)
    plot_confusion_matrix(labels, y_pred, CLASS_NAMES, OUTPUT_DIR)
    plot_confident_errors(images, labels, scores, OUTPUT_DIR)


if __name__ == '__main__':
    main()
