from keras import Sequential, layers
from keras.applications import ConvNeXtTiny


def build_base_model(image_size):
    return ConvNeXtTiny(
        include_top=False,
        include_preprocessing=True,
        weights="imagenet",
        input_shape=(image_size, image_size, 3),
        pooling="avg",
        name="convnext_tiny",
    )


def configure_trainable(base_model, unfreeze_last):

    base_model.trainable = False
    for layer in base_model.layers[-unfreeze_last:]:
        layer.trainable = True


def build_model(image_size, num_classes, dropout, unfreeze_last):
    base_model = build_base_model(image_size)
    configure_trainable(base_model, unfreeze_last)

    model = Sequential()
    model.add(base_model)
    model.add(layers.BatchNormalization())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(num_classes, activation="softmax"))
    return model