import pandas as pd
import tensorflow as tf
import os




def load_preprocess_image(image_path, image_size):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [image_size, image_size])
    image = image / 255.0

    return image

def image_augmentation(image):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    image = tf.image.random_saturation(image, lower=0.9, upper=1.1)

    return image


def generate_dataset(df: pd.DataFrame, image_size, directory, num_classes, data_augment=False):
    image_paths = df['Filename'].apply(lambda i: os.path.join(directory, i)).tolist()
    labels = df['Label'].tolist()

    labels = tf.keras.utils.to_categorical(labels, num_classes)

    ds = tf.data.Dataset.from_tensor_slices((image_paths, labels))

    ds = ds.map(lambda x, y: (load_preprocess_image(x, image_size), y), num_parallel_calls=tf.data.experimental.AUTOTUNE)

    if data_augment:
        ds = ds.map(lambda x, y: (image_augmentation(x), y), num_parallel_calls=tf.data.experimental.AUTOTUNE)

    ds = ds.shuffle(buffer_size=len(df))
    ds = ds.batch(32)
    ds = ds.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

    return ds

