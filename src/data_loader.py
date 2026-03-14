import os
import subprocess
import shutil
from pathlib import Path

def download_voxconverse(data_dir="data"):
    """Downloads the VoxConverse dataset and labels to the data directory."""
    audio_dir = Path(data_dir) / "audio"
    labels_dir = Path(data_dir) / "labels"
    
    audio_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    zip_path = Path(data_dir) / "voxconverse_dev_wav.zip"
    
    if not zip_path.exists():
        print("Downloading VoxConverse audio...")
        subprocess.run([
            "wget", "-nc", "https://www.robots.ox.ac.uk/~vgg/data/voxconverse/data/voxconverse_dev_wav.zip",
            "-P", str(data_dir)
        ], check=True)
        
    if not any(audio_dir.iterdir()):
        print("Extracting audio...")
        subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(audio_dir)], check=True)
        
    repo_path = Path(data_dir) / "voxconverse_repo"
    if not repo_path.exists():
        print("Cloning VoxConverse labels repo...")
        subprocess.run([
            "git", "clone", "https://github.com/joonson/voxconverse.git", str(repo_path)
        ], check=True)
        
    # Copy labels
    print("Copying labels...")
    source_labels = repo_path / "dev"
    if source_labels.exists():
        for label_file in source_labels.glob("*.rttm"):
            shutil.copy(label_file, labels_dir)
    print("Dataset ready.")

if __name__ == "__main__":
    download_voxconverse()
