import numpy as np

def predict_audio(audio):
    # Dummy prediction
    result = np.random.choice(["Real", "Fake"])
    confidence = round(np.random.uniform(75, 92), 2)
    return result, confidence
