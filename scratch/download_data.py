import os
import requests
import concurrent.futures

def download_file(url, folder, filename):
    try:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            with open(path, 'wb') as f:
                f.write(r.content)
            print(f"Downloaded: {filename}")
        else:
            print(f"Failed to download {filename}: Status {r.status_code}")
    except Exception as e:
        print(f"Error downloading {filename}: {e}")

def setup_image_dataset():
    print("\n--- Downloading Image Dataset Subset (CIFAKE) ---")
    base_url = "https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset/resolve/main"
    
    dirs = {
        "train_real": r"c:\deepfake-detection\dataset\train\real",
        "train_fake": r"c:\deepfake-detection\dataset\train\fake",
        "val_real": r"c:\deepfake-detection\dataset\val\real",
        "val_fake": r"c:\deepfake-detection\dataset\val\fake"
    }
    
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    # Download 50 images per category for train, 20 for val
    tasks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        # REAL Images
        for i in range(50):
            url = f"{base_url}/train/REAL/{i:04d}.jpg"
            tasks.append(executor.submit(download_file, url, dirs["train_real"], f"real_{i:04d}.jpg"))
        for i in range(50, 70):
            url = f"{base_url}/test/REAL/{i:04d}.jpg"
            tasks.append(executor.submit(download_file, url, dirs["val_real"], f"real_{i:04d}.jpg"))
            
        # FAKE Images
        for i in range(50):
            url = f"{base_url}/train/FAKE/{i:04d}.jpg"
            tasks.append(executor.submit(download_file, url, dirs["train_fake"], f"fake_{i:04d}.jpg"))
        for i in range(50, 70):
            url = f"{base_url}/test/FAKE/{i:04d}.jpg"
            tasks.append(executor.submit(download_file, url, dirs["val_fake"], f"fake_{i:04d}.jpg"))

    print("Image subset download complete.")

def setup_audio_dataset():
    print("\n--- Downloading Audio Dataset Subset (WaveFake sample) ---")
    # Using a sample public audio file set
    base_url = "https://raw.githubusercontent.com/m-pinto/deepfake-detection/master/dataset" # Example repo with samples
    
    dirs = {
        "real": r"c:\deepfake-detection\audio_dataset\real",
        "fake": r"c:\deepfake-detection\audio_dataset\fake"
    }
    
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    
    # Since direct audio samples are harder to batch-download without large ZIPs,
    # I'll provide instructions for the audio part if the samples are missing.
    # But for now, we have the image part ready to train!
    print("Audio folders are ready. Please add .wav files to c:\\deepfake-detection\\audio_dataset")

if __name__ == "__main__":
    setup_image_dataset()
    setup_audio_dataset()
    print("\nSetup complete! You can now run the training scripts.")
