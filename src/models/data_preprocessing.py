import os

import pandas as pd
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE


def load_preprocess_image(image_path, image_size):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [image_size, image_size])

    return image


def image_augmentation(image):
   
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=25.0)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    image = tf.image.random_saturation(image, lower=0.9, upper=1.1)
    return tf.clip_by_value(image, 0.0, 255.0)


def generate_dataset(
        df: pd.DataFrame, 
        image_size, 
        directory, 
        num_classes,
        batch_size=32, 
        data_augment=False, 
        shuffle=False
    ):

    image_paths = df["Filename"].apply(lambda i: os.path.join(directory, i)).tolist()
    labels = tf.keras.utils.to_categorical(df["Label"].tolist(), num_classes)

    ds = tf.data.Dataset.from_tensor_slices((image_paths, labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(df))

    ds = ds.map(lambda x, y: (load_preprocess_image(x, image_size), y), num_parallel_calls=AUTOTUNE)

    if data_augment:
        ds = ds.map(lambda x, y: (image_augmentation(x), y), num_parallel_calls=AUTOTUNE)

    return ds.batch(batch_size).prefetch(AUTOTUNE)