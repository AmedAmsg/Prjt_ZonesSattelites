import numpy as np


def predict_dataset(model, ds):
    y_true, probs = [], []
    for x, y in ds:
        probs.append(model.predict_on_batch(x))
        y_true.append(y.numpy())
    probs = np.concatenate(probs)
    y_true = np.concatenate(y_true)
    return y_true.argmax(axis=1), probs.argmax(axis=1)