import argparse

import matplotlib.pyplot as plt
from PIL import Image

from models.config import MODEL_PATH
from predictor import Predictor


def predict_single(image):
    
    predictor = Predictor(MODEL_PATH)
    result = predictor.predict(image)

    print(f"\nPrédiction : {result['label']} ({result['confidence']:.1%})")
    for name, p in result["top_k"]:
        print(f"  {name:<22} {p:.1%}")



if __name__ == "__main__":
    predict_single()

