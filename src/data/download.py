"""
Data download script for Telco Customer Churn dataset.

WHY THIS EXISTS:
  Instead of committing a CSV to git (bad practice for large files),
  we provide a reproducible script anyone can run to get the data.
  This is the industry standard approach.

USAGE:
  python src/data/download.py
  python src/data/download.py --force   # re-download even if file exists
"""

import os
import sys
import argparse

import requests
import yaml
from loguru import logger


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load YAML config file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def download_dataset(url: str, output_path: str, force: bool = False) -> str:
    """
    Download the Telco churn CSV from a public URL.

    Args:
        url: Source URL (GitHub raw content)
        output_path: Where to save the file (e.g., data/raw/...)
        force: If True, re-download even if file already exists

    Returns:
        Absolute path to the downloaded file

    Raises:
        requests.HTTPError: If the download request fails
        OSError: If the file cannot be written to disk
    """
    abs_path = os.path.abspath(output_path)

    # Skip download if file already exists and force=False
    if os.path.exists(abs_path) and not force:
        size_mb = os.path.getsize(abs_path) / (1024 * 1024)
        logger.info(f"Dataset already exists at {abs_path} ({size_mb:.2f} MB). Use --force to re-download.")
        return abs_path

    # Create parent directories if they don't exist
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)

    logger.info(f"Downloading dataset from: {url}")

    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()  # Raises HTTPError for 4xx/5xx responses

    # Write file in chunks to handle large files gracefully
    total_bytes = 0
    chunk_size = 8192
    with open(abs_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                total_bytes += len(chunk)

    size_mb = total_bytes / (1024 * 1024)
    logger.success(f"Downloaded {size_mb:.2f} MB -> {abs_path}")
    return abs_path


def verify_dataset(file_path: str) -> bool:
    """
    Verify the downloaded CSV has the expected structure.

    WHY: A corrupted or partial download would cause cryptic errors later.
    Better to catch it here with a clear message.

    Returns:
        True if the file looks valid, False otherwise
    """
    import pandas as pd

    expected_columns = {
        "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
        "tenure", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
    }

    try:
        df = pd.read_csv(file_path)
        missing_cols = expected_columns - set(df.columns)

        if missing_cols:
            logger.warning(f"Missing expected columns: {missing_cols}")
            return False

        if len(df) < 7000:
            logger.warning(f"File has only {len(df)} rows (expected ~7043). Possibly truncated.")
            return False

        logger.info(f"Dataset verified: {len(df)} rows x {len(df.columns)} columns")
        return True

    except Exception as e:
        logger.error(f"Verification failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Download the Telco Customer Churn dataset"
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to config file (default: config/config.yaml)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if file already exists"
    )
    args = parser.parse_args()

    # Setup logging
    logger.remove()
    logger.add(sys.stdout, format="{time:HH:mm:ss} | {level} | {message}", level="INFO")

    # Load config
    config = load_config(args.config)
    url = config["data"]["download_url"]
    output_path = config["data"]["raw_path"]

    # Download
    file_path = download_dataset(url, output_path, force=args.force)

    # Verify
    if verify_dataset(file_path):
        logger.success("Dataset ready. You can now run the preprocessing pipeline.")
    else:
        logger.error("Dataset verification failed. Please check the file and try again.")
        sys.exit(1)


if __name__ == "__main__":
    main()
