"""
generate_models.py
==================
Run this ONCE before starting the backend.
It creates properly-structured .h5 Keras models + calibration JSON files
so app.py can load and serve predictions immediately.

These are random-weight models — predictions will be random until you
train with real data using train_image.py / train_audio.py.
But the server will start, routes will work, and the UI will function.

Usage:
    python generate_models.py
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization,
    Conv1D, MaxPooling1D, GlobalAveragePooling1D,
    Input, Bidirectional, LSTM, Concatenate
)
from tensorflow.keras.models import Model

os.makedirs('models', exist_ok=True)

# ── Image model ──────────────────────────────────────────────────────────────
print("Building image model (MobileNetV2)...")
base = MobileNetV2(weights=None, include_top=False, input_shape=(224, 224, 3))
x   = GlobalAveragePooling2D()(base.output)
x   = Dense(512, activation='relu')(x)
x   = BatchNormalization()(x)
x   = Dropout(0.45)(x)
x   = Dense(256, activation='relu')(x)
x   = BatchNormalization()(x)
x   = Dropout(0.35)(x)
x   = Dense(128, activation='relu')(x)
x   = Dropout(0.25)(x)
out = Dense(1, activation='sigmoid')(x)
img_model = Model(inputs=base.input, outputs=out)
img_model.save('models/image_model.h5')
print("  Saved: models/image_model.h5")

# ── Audio model ───────────────────────────────────────────────────────────────
print("Building audio model (CNN + BiLSTM)...")
MAX_FRAMES, FEAT_DIM = 200, 120
inp = Input(shape=(MAX_FRAMES, FEAT_DIM))

cnn = Conv1D(64,  kernel_size=5, activation='relu', padding='same')(inp)
cnn = BatchNormalization()(cnn)
cnn = MaxPooling1D(pool_size=2)(cnn)
cnn = Conv1D(128, kernel_size=3, activation='relu', padding='same')(cnn)
cnn = BatchNormalization()(cnn)
cnn = MaxPooling1D(pool_size=2)(cnn)
cnn = Conv1D(64,  kernel_size=3, activation='relu', padding='same')(cnn)
cnn = GlobalAveragePooling1D()(cnn)
cnn = Dropout(0.3)(cnn)

rnn = Bidirectional(LSTM(128, return_sequences=True))(inp)
rnn = Dropout(0.3)(rnn)
rnn = Bidirectional(LSTM(64,  return_sequences=False))(rnn)
rnn = Dropout(0.3)(rnn)

merged = Concatenate()([cnn, rnn])
x      = Dense(256, activation='relu')(merged)
x      = BatchNormalization()(x)
x      = Dropout(0.45)(x)
x      = Dense(128, activation='relu')(x)
x      = BatchNormalization()(x)
x      = Dropout(0.35)(x)
x      = Dense(64,  activation='relu')(x)
x      = Dropout(0.25)(x)
out    = Dense(1, activation='sigmoid')(x)

aud_model = Model(inputs=inp, outputs=out)
aud_model.save('models/audio_model.h5')
print("  Saved: models/audio_model.h5")

# ── Calibration files ─────────────────────────────────────────────────────────
# Temperature = 0.5 sharpens predictions toward 0/1 poles
# even with random weights — gives meaningful spread until trained.
for name, fname in [('image', 'image_calibration.json'),
                    ('audio', 'audio_calibration.json')]:
    calib = {'temperature': 0.5, 'confidence_high': 80, 'confidence_low': 20}
    with open(f'models/{fname}', 'w') as f:
        json.dump(calib, f, indent=2)
    print(f"  Saved: models/{fname}")

print("\nDone. Run 'python app.py' to start the server.")
print("Train with real data using train_image.py / train_audio.py for accurate results.")