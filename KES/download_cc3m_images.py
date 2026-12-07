import os
import csv
import requests
from tqdm import tqdm

CC3M_DIR = "/home/ikhlaq/CIR_Project/CC3M"

TSV_FILE = os.path.join(CC3M_DIR, "cc3m_500000.tsv")
IMAGE_DIR = os.path.join(CC3M_DIR, "images")

METADATA_FILE = os.path.join(CC3M_DIR, "metadata.csv")
FAILED_FILE = os.path.join(CC3M_DIR, "failed_urls.txt")

os.makedirs(IMAGE_DIR, exist_ok=True)

downloaded = 0
failed = 0

with open(METADATA_FILE, "w", newline="", encoding="utf-8") as metadata:
    writer = csv.writer(metadata)
    writer.writerow(["image_name", "caption", "url"])

    with open(TSV_FILE, "r", encoding="utf-8") as f:

        lines = f.readlines()

        for idx, line in enumerate(tqdm(lines)):

            try:

                caption, url = line.strip().split("\t")

                image_name = f"{idx:06d}.jpg"
                image_path = os.path.join(IMAGE_DIR, image_name)

                if os.path.exists(image_path):
                    continue

                response = requests.get(
                    url,
                    timeout=10,
                    stream=True
                )

                if response.status_code == 200:

                    with open(image_path, "wb") as img:
                        for chunk in response.iter_content(1024):
                            img.write(chunk)

                    writer.writerow(
                        [image_name, caption, url]
                    )

                    downloaded += 1

                else:

                    with open(
                        FAILED_FILE,
                        "a",
                        encoding="utf-8"
                    ) as ff:

                        ff.write(url + "\n")

                    failed += 1

            except Exception:

                with open(
                    FAILED_FILE,
                    "a",
                    encoding="utf-8"
                ) as ff:

                    ff.write(line)

                failed += 1

print("\nDownload Complete")
print(f"Downloaded: {downloaded}")
print(f"Failed: {failed}")