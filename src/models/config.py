from pathlib import Path
import os


BASE_DIR = "src/data"
ARTIFACTS_DIR = Path("artifacts")

MODEL_PATH = Path(os.path.join(ARTIFACTS_DIR, "model.keras"))
MODEL_VERSION = "1.0.0"
CONF_THRESHOLD = 0.5           
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_BATCH_SIZE = 32

IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 20

LEARNING_RATE = 1e-5
LABEL_SMOOTHING = 0.1
DROPOUT = 0.4
UNFREEZE_LAST = 20

CLASS_NAMES_LABELS = {
    0: "AnnualCrop",
    1: "Forest",
    2: "HerbaceousVegetation",
    3: "Highway",
    4: "Industrial",
    5: "Pasture",
    6: "PermanentCrop",
    7: "Residential",
    8: "River",
    9: "SeaLake",
}
CLASS_NAMES = list(CLASS_NAMES_LABELS.values())
NUM_CLASSES = len(CLASS_NAMES)