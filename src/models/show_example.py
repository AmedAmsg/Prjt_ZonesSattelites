import pandas as pd
from config import BASE_DIR, CLASS_NAMES, IMAGE_SIZE, NUM_CLASSES
from data_preprocessing import generate_dataset
from visualization import plot_dataset_examples


def main():
    train_csv = pd.read_csv(f"{BASE_DIR}/train.csv")
    ds = generate_dataset(train_csv, IMAGE_SIZE, BASE_DIR, NUM_CLASSES, data_augment=True, shuffle=True)
    images, labels = next(iter(ds))
    plot_dataset_examples(images.numpy(), labels.numpy(), CLASS_NAMES)


if __name__ == "__main__":
    main()