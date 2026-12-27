import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, log_loss

from src.config import CLASS_NAMES, CLASSES, RESULTS_DIR

# Une erreur est dite confiante au-dessus de ce score
HIGH_CONFIDENCE = 0.90


def save_figure(filename, folder=RESULTS_DIR):
    """Enregistre le graphique courant puis l'affiche."""
    folder.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(folder / filename, dpi=150, bbox_inches='tight')
    print(f"Graphique sauvegardé : {folder / filename}")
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


def plot_confusion_matrix(y_true, y_pred, class_names=CLASSES, folder=RESULTS_DIR):
    """Matrice de confusion."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Matrice de confusion')
    plt.ylabel('Vraie classe')
    plt.xlabel('Classe prédite')

    save_figure('confusion_matrix.png', folder)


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


def plot_confident_errors(images, labels, scores, folder, num_errors=8):
    """Affiche les erreurs pour lesquelles le modèle était le plus confiant."""
    y_pred = np.argmax(scores, axis=1)
    confidence = np.max(scores, axis=1)

    # Indices des erreurs, de la plus confiante à la moins confiante
    errors = np.where(y_pred != labels)[0]
    errors = errors[np.argsort(-confidence[errors])][:num_errors]

    plt.figure(figsize=(16, 11))
    for i, idx in enumerate(errors):
        plt.subplot(2, 4, i + 1)
        plt.imshow(images[idx])
        plt.title(f'Vrai : {CLASS_NAMES[labels[idx]]}\n'
                  f'Prédit : {CLASS_NAMES[y_pred[idx]]}\n'
                  f'Confiance : {confidence[idx] * 100:.2f} %', fontsize=11)
        plt.axis('off')

    save_figure('confident_errors.png', folder)


def compute_metrics(labels, scores):
    """Calcule les métriques à partir des scores du modèle."""
    y_pred = np.argmax(scores, axis=1)
    confidence = np.max(scores, axis=1)
    errors = y_pred != labels
    notumor = CLASSES.index('notumor')

    report = classification_report(labels, y_pred, labels=range(len(CLASSES)),
                                   target_names=CLASSES, output_dict=True,
                                   zero_division=0)
    per_class = {}
    for name in CLASSES:
        per_class[name] = {
            'precision': float(report[name]['precision']),
            'recall': float(report[name]['recall']),
            'f1': float(report[name]['f1-score']),
            'num_images': int(report[name]['support'])
        }

    return {
        'num_images': len(labels),
        'accuracy': float(np.mean(~errors)),
        'f1_macro': float(report['macro avg']['f1-score']),
        'loss': float(log_loss(labels, scores, labels=range(len(CLASSES)))),
        'per_class': per_class,
        # Tumeurs manquées et fausses alertes
        'tumors_predicted_notumor': int(np.sum((labels != notumor) & (y_pred == notumor))),
        'notumor_predicted_tumor': int(np.sum((labels == notumor) & (y_pred != notumor))),
        'errors': int(np.sum(errors)),
        'confident_errors': int(np.sum(errors & (confidence > HIGH_CONFIDENCE)))
    }


def print_metrics(metrics):
    """Affiche les métriques dans le terminal."""
    print(f"Images : {metrics['num_images']}")
    print(f"Accuracy : {metrics['accuracy'] * 100:.2f} %")
    print(f"F1 macro : {metrics['f1_macro']:.4f}")
    print(f"Perte : {metrics['loss']:.4f}")
    print(f"{'Classe':<12}{'Précision':>10}{'Rappel':>10}{'F1':>10}{'Images':>10}")
    for name, values in metrics['per_class'].items():
        print(f"{name:<12}{values['precision']:>10.4f}{values['recall']:>10.4f}"
              f"{values['f1']:>10.4f}{values['num_images']:>10}")
    print(f"Tumeurs classées notumor : {metrics['tumors_predicted_notumor']}")
    print(f"Images notumor classées tumeur : {metrics['notumor_predicted_tumor']}")
    print(f"Erreurs : {metrics['errors']}")
    print(f"Erreurs avec confiance > {HIGH_CONFIDENCE:.2f} : {metrics['confident_errors']}")


def evaluate_model(model, images, labels, return_details=False):
    """Évalue le modèle et affiche les métriques.

    Renvoie les classes prédites (utilisées par train.py),
    ou les métriques et les scores si return_details=True.
    """
    scores = model.predict(images, verbose=0)
    metrics = compute_metrics(labels, scores)
    print_metrics(metrics)

    if return_details:
        return metrics, scores
    return np.argmax(scores, axis=1)
