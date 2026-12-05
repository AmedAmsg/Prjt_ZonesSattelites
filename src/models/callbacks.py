from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint


def get_callbacks(artifacts_dir):

    return [
        EarlyStopping(
            monitor="val_accuracy", 
            mode="max", 
            patience=3,
            restore_best_weights=True
        ),

        ReduceLROnPlateau(
            monitor="val_loss", 
            factor=0.5, 
            patience=2, 
            min_lr=1e-6
        ),

        ModelCheckpoint(
            filepath=str(artifacts_dir / "model.keras"),
            monitor="val_accuracy", 
            mode="max", 
            save_best_only=True
        ),
    ]