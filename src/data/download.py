import os
import tarfile
import requests


def download_file(url, save_path):
    """
    Download a file from a URL and save it to the specified path.

    Args:
        url (str): URL to download the file from
        save_path (str): Path where the file will be saved
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Request the file
    response = requests.get(url, stream=True)
    response.raise_for_status()  # Ensure we got a valid response

    # Save the file
    with open(save_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

    print(f"File downloaded to {save_path}")


def extract_tar_gz(tar_path, extract_path):
    """
    Extract a tar.gz file to the specified directory.

    Args:
        tar_path (str): Path to the tar.gz file
        extract_path (str): Directory where the contents will be extracted
    """
    # Create extraction directory if it doesn't exist
    os.makedirs(extract_path, exist_ok=True)

    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=extract_path)

    print(f"File extracted to {extract_path}")

    # Remove the original tar.gz file after extraction
    if os.path.exists(tar_path):
        os.remove(tar_path)
        print(f"Original tar.gz file {tar_path} has been removed")


def download_longmemeval_dataset(download_dir="./dataset", extract_dir="./dataset/raw"):
    """
    Download and extract the LongMemEval dataset from Google Drive.

    Args:
        download_dir (str): Directory to save downloaded files
        extract_dir (str): Directory to extract dataset
    """
    # Create directories if they don't exist
    os.makedirs(download_dir, exist_ok=True)

    # Set file paths
    file_id = "1zJgtYRFhOh5zDQzzatiddfjYhFSnyQ80"
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    tar_path = os.path.join(download_dir, "longmemeval.tar.gz")
    extract_path = os.path.join(extract_dir, "longmemeval")

    print(f"Downloading LongMemEval dataset...")

    # Download the tar.gz file
    download_file(url, tar_path)

    # Extract the file and remove the original tar.gz
    extract_tar_gz(tar_path, extract_path)

    print(f"LongMemEval dataset processing complete")


def download_locomo_dataset(download_dir="./dataset/raw"):
    """
    Download the Locomo dataset from GitHub.

    Args:
        download_dir (str): Directory to save downloaded files
    """
    # Set file paths
    url = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
    save_path = os.path.join(download_dir, "locomo", "locomo10.json")

    print(f"Downloading Locomo dataset...")

    # Download the json file
    download_file(url, save_path)

    print(f"Locomo dataset download complete")


if __name__ == "__main__":
    # Execute the download functions when the script is run directly
    print("Starting to download datasets...")

    # Download LongMemEval dataset
    download_longmemeval_dataset()

    # Download Locomo dataset
    download_locomo_dataset()

    print("All completed successfully!")
