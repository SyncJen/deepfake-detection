import os
import shutil

# Paths
BASE_DIR = r'c:\deepfake-detection'
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
AUDIO_DATASET_DIR = os.path.join(BASE_DIR, 'audio_dataset')

# Create structure
for d in ['train', 'val']:
    for c in ['real', 'fake']:
        os.makedirs(os.path.join(DATASET_DIR, d, c), exist_ok=True)

os.makedirs(os.path.join(AUDIO_DATASET_DIR, 'real'), exist_ok=True)
os.makedirs(os.path.join(AUDIO_DATASET_DIR, 'fake'), exist_ok=True)

# Copy generated images to dataset
# Real
real_img = r'C:\Users\rizwa\.gemini\antigravity\brain\3963b562-48b0-474d-9242-974766d0241a\real_sample_1_1778273147701.png'
if os.path.exists(real_img):
    shutil.copy(real_img, os.path.join(DATASET_DIR, 'train', 'real', 'real_1.png'))
    shutil.copy(real_img, os.path.join(DATASET_DIR, 'val', 'real', 'real_1.png'))

# Fake
fake_img = r'C:\Users\rizwa\.gemini\antigravity\brain\3963b562-48b0-474d-9242-974766d0241a\fake_sample_1_1778273627468.png'
if os.path.exists(fake_img):
    shutil.copy(fake_img, os.path.join(DATASET_DIR, 'train', 'fake', 'fake_1.png'))
    shutil.copy(fake_img, os.path.join(DATASET_DIR, 'val', 'fake', 'fake_1.png'))

# Audio - Use scipy test wavs as "Real"
scipy_wav = r'C:\deepfake-detection\venv\Lib\site-packages\scipy\io\tests\data\test-44100Hz-le-1ch-4bytes.wav'
if os.path.exists(scipy_wav):
    shutil.copy(scipy_wav, os.path.join(AUDIO_DATASET_DIR, 'real', 'real_1.wav'))
    shutil.copy(scipy_wav, os.path.join(AUDIO_DATASET_DIR, 'fake', 'fake_1.wav')) # Dummy fake

print("Dataset populated with sample files.")
