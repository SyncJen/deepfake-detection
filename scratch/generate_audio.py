import numpy as np
import soundfile as sf
import os

def generate_wav(path, duration=2, sr=22050):
    t = np.linspace(0, duration, int(sr * duration))
    y = 0.5 * np.sin(2 * np.pi * 440 * t)
    sf.write(path, y, sr)

base = r'c:\deepfake-detection\audio_dataset'
generate_wav(os.path.join(base, 'real', 'real_boot.wav'))
generate_wav(os.path.join(base, 'fake', 'fake_boot.wav'))
print("Generated longer bootstrap audio files.")
