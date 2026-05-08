"""
train_image.py â€” MobileNetV2 Image AI-Detector Trainer
TARGET: Real images score â‰¤ 20 AI probability Â· Fake images score â‰¥ 80 AI probability

Techniques used to enforce high-confidence separation:
  1. Focal loss        â†’ penalises uncertain predictions, forces 0/1 poles
  2. Label smoothing   â†’ prevents overfit to wrong labels
  3. Temperature scaling calibration â†’ post-hoc stretches predictions to extremes
  4. Cosine LR decay   â†’ escapes shallow local minima in fine-tuning
  5. Confidence callback â†’ monitors separation every epoch

Dataset structure:
    dataset/
        train/
            fake/   â† AI-generated images
            real/   â† authentic photographs
        val/
            fake/
            real/
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers.schedules import CosineDecayRestarts
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping,
    ReduceLROnPlateau, TensorBoard, LambdaCallback
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Paths
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
DATASET_DIR  = 'dataset'
TRAIN_DIR    = os.path.join(DATASET_DIR, 'train')
VAL_DIR      = os.path.join(DATASET_DIR, 'val')
MODEL_SAVE   = os.path.join('models', 'image_model.h5')
CALIB_SAVE   = os.path.join('models', 'image_calibration.json')
LOG_DIR      = os.path.join('logs', 'image')
os.makedirs('models', exist_ok=True)
os.makedirs(LOG_DIR,  exist_ok=True)

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Confidence targets
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
CONFIDENCE_LOW  = 20   # real  images must produce AI score â‰¤ this
CONFIDENCE_HIGH = 80   # fake  images must produce AI score â‰¥ this

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Hyperparameters
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
IMG_SIZE      = (224, 224)
BATCH_SIZE    = 32
EPOCHS_HEAD   = 2
EPOCHS_FINE   = 1
LEARN_RATE    = 1e-4
FINE_LR       = 8e-6
FINE_LAYERS   = 40
LABEL_SMOOTH  = 0.05
FOCAL_GAMMA   = 2.0

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Focal Loss
#  Forces the model toward confident predictions.
#  gamma=2: mildly uncertain samples get 4Ã— more gradient.
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def focal_loss(gamma=FOCAL_GAMMA, alpha=0.25, label_smoothing=LABEL_SMOOTH):
    def loss_fn(y_true, y_pred):
        y_true = y_true * (1.0 - label_smoothing) + 0.5 * label_smoothing
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        bce    = -(y_true * tf.math.log(y_pred) +
                   (1.0 - y_true) * tf.math.log(1.0 - y_pred))
        pt     = tf.where(tf.equal(tf.round(y_true), 1.0), y_pred, 1.0 - y_pred)
        focal  = alpha * tf.pow(1.0 - pt, gamma) * bce
        return tf.reduce_mean(focal)
    loss_fn.__name__ = 'focal_loss'
    return loss_fn

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Data generators
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=25,
    width_shift_range=0.18,
    height_shift_range=0.18,
    horizontal_flip=True,
    zoom_range=0.2,
    shear_range=0.12,
    brightness_range=[0.75, 1.3],
    channel_shift_range=15.0,
    fill_mode='reflect',
)
val_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE,
    batch_size=BATCH_SIZE, class_mode='binary', shuffle=True,
)
val_gen = val_datagen.flow_from_directory(
    VAL_DIR, target_size=IMG_SIZE,
    batch_size=BATCH_SIZE, class_mode='binary', shuffle=False,
)

print("Class indices:", train_gen.class_indices)
assert train_gen.class_indices == {'fake': 0, 'real': 1}, (
    "Rename folders so 'fake' sorts before 'real'."
)
print(f"Train: {train_gen.samples}  Val: {val_gen.samples}")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Class weights
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
n_fake  = sum(1 for f in os.listdir(os.path.join(TRAIN_DIR, 'fake'))
              if not f.startswith('.'))
n_real  = sum(1 for f in os.listdir(os.path.join(TRAIN_DIR, 'real'))
              if not f.startswith('.'))
n_total = n_fake + n_real
class_weights = {0: n_total / (2 * n_fake), 1: n_total / (2 * n_real)}
print(f"Class weights: {class_weights}")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Build model
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
base_model = MobileNetV2(weights='imagenet', include_top=False,
                         input_shape=(224, 224, 3))
base_model.trainable = False

x   = GlobalAveragePooling2D()(base_model.output)
x   = Dense(512, activation='relu')(x)
x   = BatchNormalization()(x)
x   = Dropout(0.45)(x)
x   = Dense(256, activation='relu')(x)
x   = BatchNormalization()(x)
x   = Dropout(0.35)(x)
x   = Dense(128, activation='relu')(x)
x   = Dropout(0.25)(x)
# 0 = Fake, 1 = Real   â†’   app.py: ai_score = round((1 - pred) * 100)
out = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=out)

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Confidence monitoring callback
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def confidence_monitor(epoch, logs):
    val_gen.reset()
    preds     = model.predict(val_gen, verbose=0).flatten()
    ai_scores = (1 - preds) * 100
    labels    = val_gen.classes
    fake_mask = labels == 0
    real_mask = labels == 1
    conf_f    = np.mean(ai_scores[fake_mask] >= CONFIDENCE_HIGH) * 100
    conf_r    = np.mean(ai_scores[real_mask] <= CONFIDENCE_LOW)  * 100
    print(f"\n  [Confidence] Fake>={CONFIDENCE_HIGH}%: {conf_f:.1f}% | "
          f"Real<={CONFIDENCE_LOW}%: {conf_r:.1f}%  (both should trend -> 100%)")

conf_cb = LambdaCallback(on_epoch_end=confidence_monitor)

def make_callbacks(phase='head'):
    return [
        ModelCheckpoint(MODEL_SAVE, monitor='val_auc', save_best_only=True,
                        mode='max', verbose=1),
        EarlyStopping(monitor='val_auc', patience=8, restore_best_weights=True,
                      mode='max', verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.4, patience=4,
                          min_lr=1e-8, verbose=1),
        TensorBoard(log_dir=os.path.join(LOG_DIR, phase)),
        conf_cb,
    ]

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Compile + metrics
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
#  Phase 1 â€” head only
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n=== Phase 1: Training classifier head ===")
model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_HEAD,
          class_weight=class_weights, callbacks=make_callbacks('phase1'))

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Phase 2 â€” fine-tune top layers
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print(f"\n=== Phase 2: Fine-tuning top {FINE_LAYERS} layers ===")
base_model.trainable = True
for layer in base_model.layers[:-FINE_LAYERS]:
    layer.trainable = False

lr_schedule = CosineDecayRestarts(
    initial_learning_rate=FINE_LR,
    first_decay_steps=500, t_mul=2.0, m_mul=0.9,
)
model.compile(optimizer=Adam(learning_rate=lr_schedule),
              loss=focal_loss(), metrics=metrics)

model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_FINE,
          class_weight=class_weights, callbacks=make_callbacks('phase2'))

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Temperature Scaling Calibration
#
#  Finds temperature T that stretches raw sigmoid outputs
#  toward 0 and 1 using the validation set NLL.
#  app.py loads T from image_calibration.json and applies it
#  at inference: ai_score = round((1 - sigmoid(logit/T)) * 100)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
print("\n=== Temperature scaling calibration ===")

# Build a model that outputs the pre-sigmoid logit
penultimate_output = model.layers[-1].input   # input to final Dense(1, sigmoid)
logit_model = Model(inputs=model.input, outputs=penultimate_output)

val_gen.reset()
val_logits_raw = logit_model.predict(val_gen, verbose=0) # (N, units)
weights, biases = model.layers[-1].get_weights()
val_logits = (np.dot(val_logits_raw, weights) + biases).flatten()
val_labels = val_gen.classes.astype(np.float32)

def nll_at_T(T):
    probs = tf.sigmoid(val_logits / T).numpy()
    probs = np.clip(probs, 1e-7, 1 - 1e-7)
    return -np.mean(val_labels * np.log(probs) + (1 - val_labels) * np.log(1 - probs))

temps  = np.linspace(0.1, 5.0, 500)
nlls   = [nll_at_T(t) for t in temps]
best_T = float(temps[np.argmin(nlls)])
print(f"  Optimal T = {best_T:.3f}")

# Report calibrated separation
cal_probs  = tf.sigmoid(val_logits / best_T).numpy()
ai_scores  = (1 - cal_probs) * 100
fake_mask  = val_labels == 0
real_mask  = val_labels == 1
print(f"  Fake mean AI score : {ai_scores[fake_mask].mean():.1f}  "
      f"(>={CONFIDENCE_HIGH}: {np.mean(ai_scores[fake_mask] >= CONFIDENCE_HIGH)*100:.1f}%)")
print(f"  Real mean AI score : {ai_scores[real_mask].mean():.1f}  "
      f"(<={CONFIDENCE_LOW}: {np.mean(ai_scores[real_mask] <= CONFIDENCE_LOW)*100:.1f}%)")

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
y_pred_bin = (cal_probs < 0.5).astype(int)
print(classification_report(val_labels.astype(int), y_pred_bin,
                             target_names=['fake', 'real']))
print(f"AUC-ROC : {roc_auc_score(val_labels, cal_probs):.4f}")
cm = confusion_matrix(val_labels.astype(int), y_pred_bin)
print(f"Confusion matrix:\n{cm}")
print(f"\nModel saved   : {MODEL_SAVE}")
print(f"Calibration   : {CALIB_SAVE}")
