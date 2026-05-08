import numpy as np

def predict_image(image):
    # Dummy prediction
    result = np.random.choice(["Real", "Deepfake"])
    confidence = round(np.random.uniform(80, 95), 2)
    return result, confidence
