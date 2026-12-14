import urllib.request
import zipfile
from pathlib import Path


# Dataset download URL
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/228/"
    "sms+spam+collection.zip"
)

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset directory
RAW_DATA_DIR = BASE_DIR / "data" / "raw"


def download_dataset():

    # Create directory if it doesn't exist
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataset_file = RAW_DATA_DIR / "SMSSpamCollection"

    # Avoid downloading again if dataset exists
    if dataset_file.exists():
        print("Dataset already exists!")
        return dataset_file

    zip_file = RAW_DATA_DIR / "sms_spam_collection.zip"

    print("Downloading SMS Spam Collection dataset...")

    urllib.request.urlretrieve(DATASET_URL, zip_file)

    print("Download completed!")

    # Extract dataset
    print("Extracting dataset...")

    with zipfile.ZipFile(zip_file, "r") as zip_ref:
        zip_ref.extract("SMSSpamCollection", RAW_DATA_DIR)

    print("Dataset extracted successfully!")

    return dataset_file


if __name__ == "__main__":
    download_dataset()