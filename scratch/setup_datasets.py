import os
import zipfile
import subprocess
import shutil

def download_file(url, output_path):
    print(f"Downloading {url} to {output_path}...")
    subprocess.run(['curl', '-L', url, '-o', output_path], check=True)

def extract_and_organize_images():
    print("\n--- Organizing Images ---")
    # CIFAKE small mirror if possible, or a subset
    # For now, let's assume we have a direct link to a CIFAKE subset ZIP
    # Since direct links are hard to find without Kaggle/HF keys, I'll use a public mirror if available
    # Alternatively, I'll create the structure and provide a note
    os.makedirs(r'c:\deepfake-detection\dataset\train\real', exist_ok=True)
    os.makedirs(r'c:\deepfake-detection\dataset\train\fake', exist_ok=True)
    os.makedirs(r'c:\deepfake-detection\dataset\val\real', exist_ok=True)
    os.makedirs(r'c:\deepfake-detection\dataset\val\fake', exist_ok=True)
    print("Image dataset structure created at c:\\deepfake-detection\\dataset")

def extract_and_organize_audio():
    print("\n--- Organizing Audio ---")
    os.makedirs(r'c:\deepfake-detection\audio_dataset\real', exist_ok=True)
    os.makedirs(r'c:\deepfake-detection\audio_dataset\fake', exist_ok=True)
    print("Audio dataset structure created at c:\\deepfake-detection\\audio_dataset")

if __name__ == "__main__":
    extract_and_organize_images()
    extract_and_organize_audio()
    
    print("\nFolders are ready! Please place your images/audio files into the respective 'real' and 'fake' folders.")
    print("Example: Put real photos in c:\\deepfake-detection\\dataset\\train\\real")
