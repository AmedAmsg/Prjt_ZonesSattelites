from pathlib import Path
import keras
import numpy as np
import tensorflow as tf
from src.models.config import CLASS_NAMES, IMAGE_SIZE


class Predictor:

    def __init__(self, model_path, class_names=CLASS_NAMES, image_size=IMAGE_SIZE):
        self.model = keras.saving.load_model(str(model_path))
        self.class_names = class_names
        self.image_size = image_size


    def preprocess(self, image):

        if isinstance(image, (str, Path)):
            data = tf.io.read_file(str(image))
            img = tf.image.decode_image(data, channels=3, expand_animations=False)
        else:
            img = tf.convert_to_tensor(image)
        img = tf.image.resize(img, [self.image_size, self.image_size])  # même resize qu'à l'entraînement
        return tf.cast(img, tf.float32)                                 # pas de /255


    def predict_proba(self, images):
        
        batch = tf.stack([self.preprocess(im) for im in images])
        return self.model.predict_on_batch(batch)



    def predict(self, image, top_k=3):
        probs = self.predict_proba([image])[0]
        order = np.argsort(probs)[::-1][:top_k]
        return {
            "label": self.class_names[order[0]],
            "confidence": float(probs[order[0]]),
            "top_k": [(self.class_names[i], float(probs[i])) for i in order],
            "probs": probs,
        }

