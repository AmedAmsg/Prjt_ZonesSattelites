import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def plot_dataset_examples(images, labels, class_names, n=4):
    """images: batch en [0, 255] ; labels: one-hot."""
    for idx in range(n):
        plt.figure()
        plt.imshow(np.clip(images[idx] / 255.0, 0, 1)) 
        plt.title(f"{class_names[np.argmax(labels[idx])]}")
        plt.show()


def show_final_history(history, save_path=None):
    plt.style.use("ggplot")
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))

    ax[0].set_title("Loss")
    ax[1].set_title("Accuracy")

    ax[0].plot(history.history["loss"], "r-", label="Training Loss")
    ax[0].plot(history.history["val_loss"], "g-", label="Validation Loss")
    ax[1].plot(history.history["accuracy"], "r-", label="Training Accuracy")
    ax[1].plot(history.history["val_accuracy"], "g-", label="Validation Accuracy")

    ax[0].legend(loc="upper right")
    ax[1].legend(loc="lower right")

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):

    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        display_labels=class_names,
        cmap="Blues",
        xticks_rotation=45,
        ax=ax,
    )
    plt.title("Confusion Matrix")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()