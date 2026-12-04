import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from data_preprocessing import generate_dataset

train_csv = pd.read_csv('src/data/train.csv')
val_csv = pd.read_csv('src/data/validation.csv')
test_val = pd.read_csv('src/data/test.csv')

print(f"train description: {train_csv.count()}")
print(f"validation description: {val_csv.count()}")
print(f"test description: {test_val.count()}")

base_dir = 'src/data'

train_ds = generate_dataset(train_csv, 64, base_dir, 10, data_augment=True)

data_sample = train_ds.as_numpy_iterator()
res = data_sample.next()

classNamesLabels = {
    0: 'AnnualCrop',
    1: 'Forest',
    2: 'HerbaceousVegetation',
    3: 'Highway',
    4: 'Industrial',
    5: 'Pasture',
    6: 'PermanentCrop',
    7: 'Residential',
    8: 'River',
    9: 'SeaLake'
}



for idx in range(4):
    Image = np.clip(res[0][idx], 0, 1) 
    Label = res[1][idx]
    plt.figure()
    plt.imshow(Image)
    plt.title(f"{classNamesLabels[np.argmax(Label)]} | {Label}")
    plt.show()