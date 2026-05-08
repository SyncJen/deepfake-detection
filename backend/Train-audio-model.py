"""
train_audio.py â€” CNN + LSTM Audio AI-Detector Trainer
TARGET: Real audio scores â‰¤ 20 AI probability Â· Fake audio scores â‰¥ 80 AI probability

Techniques used:
  1. Bidirectional LSTM + CNN hybrid â€” captures temporal & spectral patterns
  2. Focal loss        â†’ forces confident predictions toward 0.0 (real) / 1.0 (fake)
  3. Label smoothing   â†’ reduces overfit to noisy labels
  4. Temperature scaling calibration
  5. Class weight balancing
  6. MFCC + delta + deltaÂ² features (120-dim per frame)
  7. Confidence monitoring callback every epoch

Dataset:
    audio_dataset/
        real/   â† authentic human recordings (.wav / .mp3 / .flac / .ogg)
        fake/   â† TTS / voice-cloned / synthesized audio
"""

import os
import json
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization,
    Conv1D, MaxPooling1D, GlobalAveragePooling1D,
    Input, Bidirectional, Concatenate,
)
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping,
    ReduceLROnPlateau, TensorBoard, LambdaCallback,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers.schedules import CosineDecayRestarts

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Paths
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
DATASET_DIR  = 'audio_dataset'
MODEL_SAVE   = os.path.join('models', 'audio_model.h5')
CALIB_SAVE   = os.path.join('models', 'audio_calibration.json')
LOG_DIR      = os.path.join('logs', 'audio')
os.makedirs('models', exist_ok=True)
os.makedirs(LOG_DIR,  exist_ok=True)

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Confidence targets
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
CONFIDENCE_LOW  = 20   # real audio must produce AI score â‰¤ this
CONFIDENCE_HIGH = 80   # fake audio must produce AI score â‰¥ this

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Hyperparameters
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
N_MFCC       = 40
MAX_FRAMES   = 200
SAMPLE_RATE  = 22050
FEAT_DIM     = N_MFCC * 3   # MFCC + delta + deltaÂ²  = 120
EPOCHS       = 2
BATCH_SIZE   = 32
LEARN_RATE   = 1e-3
LABEL_SMOOTH = 0.05
FOCAL_GAMMA  = 2.0
SUPPORTED    = ('.wav', '.mp3', '.flac', '.ogg', '.m4a')

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Focal loss (same as image trainer)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def focal_loss(gamma=FOCAL_GAMMA, alpha=0.25, label_smoothing=LABEL_SMOOTH):
    def loss_fn(y_true, y_pred):
        y_true = y_true * (1.0 - label_smoothing) + 0.5 * label_smoothing
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        bce    = -(y_true * tf.math.log(y_pred) +
                   (1.0 - y_true) * tf.math.log(1.0 - y_pred))
        pt     = tf.where(tf.equal(tf.round(y_true), 1.0), y_pred, 1.0 - y_pred)
        return tf.reduce_mean(alpha * tf.pow(1.0 - pt, gamma) * bce)
    loss_fn.__name__ = 'focal_loss'
    return loss_fn

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Feature extraction
#  Output shape: (MAX_FRAMES, FEAT_DIM=120)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def extract_features(filepath, sr=SAMPLE_RATE, n_mfcc=N_MFCC, max_frames=MAX_FRAMES):
    """
    MFCC + delta + deltaÂ² stacked along the feature axis.
    Each frame carries 120-dim representation of the local spectral shape,
    its rate of change, and its acceleration â€” rich enough for LSTM to
    distinguish TTS artefacts (too-regular formants, absence of breath noise).
    """
    try:
        y, _ = librosa.load(filepath, sr=sr)

        mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)   # (n_mfcc, T)
        delta  = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)

        combined = np.vstack([mfcc, delta, delta2]).T   # (T, 120)

        if combined.shape[0] < max_frames:
            pad      = np.zeros((max_frames - combined.shape[0], combined.shape[1]))
            combined = np.vstack([combined, pad])
        else:
            combined = combined[:max_frames, :]

        return combined.astype(np.float32)

    except Exception as e:
        print(f"  Skipped {filepath}: {e}")
        return None

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Build dataset
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
features, labels = [], []

for label_name, label_val in [('real', 0), ('fake', 1)]:
    folder = os.path.join(DATASET_DIR, label_name)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Missing folder: {folder}")
    files = [f for f in os.listdir(folder) if f.lower().endswith(SUPPORTED)]
    print(f"Loading {len(files)} files from '{folder}' â€¦")
    for fname in files:
        seq = extract_features(os.path.join(folder, fname))
        if seq is not None:
            features.append(seq)
            labels.append(label_val)

X = np.array(features)   # (N, 200, 120)
y = np.array(labels)

print(f"\nTotal samples : {len(X)}")
print(f"  Real        : {(y == 0).sum()}")
print(f"  Fake        : {(y == 1).sum()}")
print(f"Input shape   : {X.shape}")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Class weights
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
cw = compute_class_weight('balanced', classes=np.unique(y), y=y)
class_weights = {i: cw[i] for i in range(len(cw))}
print(f"Class weights : {class_weights}")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Train / val split
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  CNN + Bidirectional LSTM hybrid model
#
#  CNN branch  â€” captures LOCAL frequency patterns
#                (GAN/TTS artefacts are often narrow-band)
#  LSTM branch â€” captures LONG-RANGE temporal patterns
#                (prosody, breath, unnatural regularity)
#  Merged â†’ Dense classifier
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
inp = Input(shape=(MAX_FRAMES, FEAT_DIM))

# â”€â”€ CNN branch â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
cnn = Conv1D(64,  kernel_size=5, activation='relu', padding='same')(inp)
cnn = BatchNormalization()(cnn)
cnn = MaxPooling1D(pool_size=2)(cnn)
cnn = Conv1D(128, kernel_size=3, activation='relu', padding='same')(cnn)
cnn = BatchNormalization()(cnn)
cnn = MaxPooling1D(pool_size=2)(cnn)
cnn = Conv1D(64,  kernel_size=3, activation='relu', padding='same')(cnn)
cnn = GlobalAveragePooling1D()(cnn)
cnn = Dropout(0.3)(cnn)

# â”€â”€ Bidirectional LSTM branch â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
rnn = Bidirectional(LSTM(128, return_sequences=True))(inp)
rnn = Dropout(0.3)(rnn)
rnn = Bidirectional(LSTM(64,  return_sequences=False))(rnn)
rnn = Dropout(0.3)(rnn)

# â”€â”€ Merge â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
merged = Concatenate()([cnn, rnn])
x      = Dense(256, activation='relu')(merged)
x      = BatchNormalization()(x)
x      = Dropout(0.45)(x)
x      = Dense(128, activation='relu')(x)
x      = BatchNormalization()(x)
x      = Dropout(0.35)(x)
x      = Dense(64,  activation='relu')(x)
x      = Dropout(0.25)(x)
# 1.0 = Fake, 0.0 = Real
# app.py: ai_score = round(pred * 100)
out    = Dense(1, activation='sigmoid')(x)

model = Model(inputs=inp, outputs=out)

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Compile
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
metrics = [
    'accuracy',
    tf.keras.metrics.AUC(name='auc'),
    tf.keras.metrics.Precision(name='precision'),
    tf.keras.metrics.Recall(name='recall'),
]
model.compile(optimizer=Adam(learning_rate=LEARN_RATE),
              loss=focal_loss(), metrics=metrics)
model.summary()

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Confidence monitoring callback
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def confidence_monitor(epoch, logs):
    preds     = model.predict(X_val, verbose=0).flatten()
    ai_scores = preds * 100             # 1.0 = fake -> 100% AI
    fake_mask = y_val == 1
    real_mask = y_val == 0
    conf_f    = np.mean(ai_scores[fake_mask] >= CONFIDENCE_HIGH) * 100
    conf_r    = np.mean(ai_scores[real_mask] <= CONFIDENCE_LOW)  * 100
    print(f"\n  [Confidence] Fake>={CONFIDENCE_HIGH}%: {conf_f:.1f}% | "
          f"Real<={CONFIDENCE_LOW}%: {conf_r:.1f}%  (both -> 100%)")

conf_cb = LambdaCallback(on_epoch_end=confidence_monitor)

callbacks = [
    ModelCheckpoint(MODEL_SAVE, monitor='val_auc', save_best_only=True,
                    mode='max', verbose=1),
    EarlyStopping(monitor='val_auc', patience=12, restore_best_weights=True,
                  mode='max', verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.4, patience=5,
                      min_lr=1e-8, verbose=1),
    TensorBoard(log_dir=LOG_DIR),
    conf_cb,
]

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Train
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
)

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Temperature Scaling Calibration
#
#  Stretches soft predictions to confident extremes.
#  We find temperature T that minimises NLL on val set.
#  app.py reads audio_calibration.json to apply T.
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n=== Temperature scaling calibration ===")

# Get logits from the layer before the final sigmoid
# The final Dense(1, sigmoid) layer: output = sigmoid(WÂ·x + b)
# Logit = WÂ·x + b  (pre-activation)
pre_sigmoid_model = Model(inputs=model.input, outputs=model.layers[-1].input)
val_pre = pre_sigmoid_model.predict(X_val, verbose=0)
weights, biases = model.layers[-1].get_weights()
val_logits = (np.dot(val_pre, weights) + biases).flatten()
val_labels = y_val.astype(np.float32)

def nll_at_T(T):
    probs = 1.0 / (1.0 + np.exp(-val_logits / T))
    probs = np.clip(probs, 1e-7, 1 - 1e-7)
    return -np.mean(val_labels * np.log(probs) + (1 - val_labels) * np.log(1 - probs))

temps  = np.linspace(0.1, 5.0, 500)
best_T = float(temps[np.argmin([nll_at_T(t) for t in temps])])
print(f"  Optimal T = {best_T:.3f}")

cal_probs  = 1.0 / (1.0 + np.exp(-val_logits / best_T))
ai_scores  = cal_probs * 100
fake_mask  = val_labels == 1.0
real_mask  = val_labels == 0.0

print(f"  Fake mean AI score : {ai_scores[fake_mask].mean():.1f}  "
      f"(>={CONFIDENCE_HIGH}%: {np.mean(ai_scores[fake_mask] >= CONFIDENCE_HIGH)*100:.1f}%)")
print(f"  Real mean AI score : {ai_scores[real_mask].mean():.1f}  "
      f"(<={CONFIDENCE_LOW}%: {np.mean(ai_scores[real_mask] <= CONFIDENCE_LOW)*100:.1f}%)")

calib = {
    'temperature':     best_T,
    'confidence_high': CONFIDENCE_HIGH,
    'confidence_low':  CONFIDENCE_LOW,
}
with open(CALIB_SAVE, 'w') as f:
    json.dump(calib, f, indent=2)
print(f"  Saved: {CALIB_SAVE}")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Final evaluation
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n=== Final evaluation (calibrated) ===")
y_pred_bin = (cal_probs >= 0.5).astype(int)
print(classification_report(val_labels.astype(int), y_pred_bin,
                             target_names=['real', 'fake']))
print(f"AUC-ROC : {roc_auc_score(val_labels, cal_probs):.4f}")
cm = confusion_matrix(val_labels.astype(int), y_pred_bin)
print(f"Confusion matrix:\n{cm}")
print(f"\nModel saved   : {MODEL_SAVE}")
print(f"Calibration   : {CALIB_SAVE}")
