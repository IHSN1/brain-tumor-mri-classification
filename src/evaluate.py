import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from src.config import CLASSES, RESULTS_DIR


def save_figure(filename):
    """Enregistre le graphique courant dans results/ puis l'affiche."""
    RESULTS_DIR.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches='tight')
    print(f"Graphique sauvegardé : {RESULTS_DIR / filename}")
    plt.show()


def plot_training_history(history):
    """Courbes de précision et de perte."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    axes[0].plot(history.history['accuracy'], 'b-', label='Train')
    axes[0].plot(history.history['val_accuracy'], 'r-', label='Validation')
    axes[0].set_title('Précision du modèle')
    axes[0].set_xlabel('Époque')
    axes[0].set_ylabel('Précision')

    axes[1].plot(history.history['loss'], 'b-', label='Train')
    axes[1].plot(history.history['val_loss'], 'r-', label='Validation')
    axes[1].set_title('Perte du modèle')
    axes[1].set_xlabel('Époque')
    axes[1].set_ylabel('Perte')

    for ax in axes:
        ax.legend()
        ax.grid(True, alpha=0.3)

    save_figure('training_history.png')


def plot_confusion_matrix(y_true, y_pred):
    """Matrice de confusion."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Matrice de confusion')
    plt.ylabel('Vraie classe')
    plt.xlabel('Classe prédite')

    save_figure('confusion_matrix.png')


def plot_sample_predictions(X_test, y_test, y_pred, num_samples=12):
    """Exemples de prédictions tirés au hasard."""
    plt.figure(figsize=(15, 10))
    indices = np.random.choice(len(X_test), num_samples, replace=False)

    for i, idx in enumerate(indices):
        plt.subplot(3, 4, i + 1)
        plt.imshow(X_test[idx])
        # Vert si la prédiction est correcte, rouge sinon
        color = 'green' if y_test[idx] == y_pred[idx] else 'red'
        plt.title(f'Vrai : {CLASSES[y_test[idx]]}\nPrédit : {CLASSES[y_pred[idx]]}',
                  color=color, fontsize=10)
        plt.axis('off')

    save_figure('sample_predictions.png')


def evaluate_model(model, X_test, y_test):
    """Affiche les métriques sur le test et renvoie les classes prédites."""
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Précision sur le test : {test_accuracy * 100:.2f} %")
    print(f"Perte sur le test : {test_loss:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print(classification_report(y_test, y_pred, target_names=CLASSES))
    return y_pred
