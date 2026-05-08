# Deepfake Detection System

An AI-powered forensic tool designed to detect manipulated images and audio using state-of-the-art deep learning architectures.

## Features
- **Image Analysis**: Uses **MobileNetV2** with temperature-scaled calibration to identify AI-generated artifacts.
- **Audio Analysis**: Implements a hybrid **CNN-LSTM** model to detect synthetic voice and vocoder patterns.
- **Forensic UI**: A premium dark-themed dashboard providing detailed technical breakdowns and confidence scores.
- **Calibrated Thresholds**: Enforced 80% (AI) / 20% (Original) confidence logic for reliable results.

## Tech Stack
- **Backend**: Python, Flask, TensorFlow, Keras, Librosa, Scikit-learn
- **Frontend**: HTML5, CSS3 (Vanilla), JavaScript (ES6+)
- **Analysis**: Focal Loss, Temperature Scaling, MFCC Feature Extraction

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/SyncJen/deepfake-detection.git
   cd deepfake-detection
   ```

2. **Set up virtual environment**:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r backend/requirements.txt
   ```

4. **Initialize Models**:
   ```bash
   python backend/Generate_Model.py
   ```

## Usage

1. **Start the server**:
   ```bash
   python backend/app.py
   ```
2. **Access the UI**:
   Open `http://localhost:8000` in your browser.

## Training
To train the models on your own datasets:
- Image: `python backend/Train-image-model.py`
- Audio: `python backend/Train-audio-model.py`

Place your samples in the `dataset/` and `audio_dataset/` directories respectively.

## License
MIT License
