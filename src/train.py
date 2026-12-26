# À lancer depuis la racine du projet : python -m src.train
from tensorflow import keras

from src.config import (BASELINE_MODEL_PATH, BATCH_SIZE, EPOCHS,
                        NEW_MODEL_PATH, TRAIN_DIR)
from src.data import load_data, split_data
from src.evaluate import (evaluate_model, plot_confusion_matrix,
                          plot_sample_predictions, plot_training_history)
from src.model import create_model


def main():
    # Sécurité : le modèle de référence ne doit pas être écrasé
    if NEW_MODEL_PATH == BASELINE_MODEL_PATH:
        print("Erreur : NEW_MODEL_PATH doit être différent du modèle de référence.")
        return

    X, y = load_data(TRAIN_DIR)
    if len(X) == 0:
        print(f"Erreur : aucune image chargée depuis {TRAIN_DIR}")
        return

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    model = create_model()
    model.summary()

    # Arrêt si la perte de validation ne baisse plus
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    # Réduit le taux d'apprentissage quand la perte stagne
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )

    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )

    model.save(NEW_MODEL_PATH)
    print(f"Modèle sauvegardé : {NEW_MODEL_PATH}")

    y_pred = evaluate_model(model, X_test, y_test)
    plot_training_history(history)
    plot_confusion_matrix(y_test, y_pred)
    plot_sample_predictions(X_test, y_test, y_pred)


if __name__ == '__main__':
    main()
