import pandas as pd
from keras.losses import CategoricalCrossentropy
from keras.metrics import CategoricalAccuracy
from keras.optimizers import Adam
from callbacks import get_callbacks
from config import (ARTIFACTS_DIR, BASE_DIR, BATCH_SIZE, CLASS_NAMES, DROPOUT, EPOCHS,
                    IMAGE_SIZE, LABEL_SMOOTHING, LEARNING_RATE, NUM_CLASSES,
                    UNFREEZE_LAST)
from data_preprocessing import generate_dataset
from evaluation import predict_dataset
from model import build_model
from visualization import plot_confusion_matrix, show_final_history


def main():

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


    train_csv = pd.read_csv(f"{BASE_DIR}/train.csv")
    val_csv = pd.read_csv(f"{BASE_DIR}/validation.csv")
    test_csv = pd.read_csv(f"{BASE_DIR}/test.csv")


    print(f"train: {len(train_csv)} | validation: {len(val_csv)} | test: {len(test_csv)}")


    train_ds = generate_dataset(train_csv, IMAGE_SIZE, BASE_DIR, NUM_CLASSES, BATCH_SIZE, data_augment=True, shuffle=True)
    val_ds = generate_dataset(val_csv, IMAGE_SIZE, BASE_DIR, NUM_CLASSES, BATCH_SIZE)
    test_ds = generate_dataset(test_csv, IMAGE_SIZE, BASE_DIR, NUM_CLASSES, BATCH_SIZE)


    model = build_model(IMAGE_SIZE, NUM_CLASSES, DROPOUT, UNFREEZE_LAST)
    base_model = model.get_layer("convnext_tiny")
    print(f"params: {base_model.count_params()} | layers: {len(base_model.layers)}")

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss=CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=[CategoricalAccuracy(name="accuracy")],
    )
    print(f"paramètres entraînables: {sum(w.numpy().size for w in model.trainable_weights)}")


    history = model.fit(train_ds, epochs=EPOCHS, validation_data=val_ds, callbacks=get_callbacks(ARTIFACTS_DIR))
    
    show_final_history(history, ARTIFACTS_DIR / "history.png")

    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    print("\nrésultat final:")
    print(f"Accuracy test : {test_acc:.2%}")
    print(f"Loss test     : {test_loss:.4f}")

    y_true, y_pred = predict_dataset(model, test_ds)
    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES, ARTIFACTS_DIR / "confusion.png")


if __name__ == "__main__":
    main()