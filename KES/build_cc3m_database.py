import os
import csv
import torch
import clip

from PIL import Image
from tqdm import tqdm

from data_utils import targetpad_transform


# Configuration

CC3M_DIR = "/home/ikhlaq/CIR_Project/CC3M"

IMAGE_DIR = os.path.join(
    CC3M_DIR,
    "images"
)

METADATA_FILE = os.path.join(
    CC3M_DIR,
    "metadata.csv"
)

OUTPUT_DATABASE = os.path.join(
    CC3M_DIR,
    "cc3m_500000_database.pt"
)


CLIP_MODEL_NAME = "RN50x4"

TARGET_RATIO = 1.25


# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


print("CC3M CLIP KNOWLEDGE DATABASE")


print(f"Device       : {DEVICE}")
print(f"CLIP model   : {CLIP_MODEL_NAME}")
print(f"Target ratio : {TARGET_RATIO}")

if DEVICE == "cuda":
    print(
        f"GPU          : "
        f"{torch.cuda.get_device_name(0)}"
    )


# Load CLIP

print("\nLoading CLIP model...")

clip_model, clip_preprocess = clip.load(
    CLIP_MODEL_NAME,
    device=DEVICE,
    jit=False
)

clip_model = clip_model.float()
clip_model.eval()


# Use ConFus-Net TargetPad preprocessing

input_dim = clip_model.visual.input_resolution

print(f"Input resolution : {input_dim}")

preprocess = targetpad_transform(
    TARGET_RATIO,
    input_dim
)


# CLIP output dimension

feature_dim = clip_model.visual.output_dim

print(f"CLIP output dimension : {feature_dim}")


# Read metadata

print("\nReading metadata...")

with open(
    METADATA_FILE,
    "r",
    encoding="utf-8"
) as f:

    reader = csv.DictReader(f)

    rows = list(reader)


print(
    f"Metadata entries : {len(rows)}"
)


# Generate image embeddings

database = []

successful = 0
skipped = 0

print("\nGenerating CLIP embeddings...\n")


for row in tqdm(rows):

    image_name = row["image_name"]
    caption = row["caption"]
    url = row["url"]

    image_path = os.path.join(
        IMAGE_DIR,
        image_name
    )

    # Check image existence
    
    if not os.path.exists(image_path):

        skipped += 1
        continue

    try:

        # Load image
        
        image = Image.open(
            image_path
        ).convert("RGB")

        # Apply same TargetPad preprocessing
        # used by ConFus-Net
        
        image_input = preprocess(
            image
        ).unsqueeze(0).to(DEVICE)

        # Extract CLIP image embedding
        
        with torch.no_grad():

            image_features = (
                clip_model.encode_image(
                    image_input
                )
            )

            image_features = (
                image_features.float()
            )

            # Normalize because the FAISS index
            # will use inner-product similarity
            image_features = torch.nn.functional.normalize(
                image_features,
                dim=-1
            )

        # Store database entry
        
        database.append(
            {
                "image_name": image_name,
                "caption": caption,
                "url": url,
                "embedding": image_features.cpu()
            }
        )

        successful += 1

    except Exception as e:

        print(
            f"\nSkipping {image_name}: {e}"
        )

        skipped += 1



# Save database
print("\nSaving database...")

torch.save(
    database,
    OUTPUT_DATABASE
)


# Final verification

print("CLIP EMBEDDING GENERATION COMPLETE")

print(
    f"Metadata entries : {len(rows)}"
)

print(
    f"Successful : {successful}"
)

print(
    f"Skipped    : {skipped}"
)

print(
    f"Database entries : {len(database)}"
)

if len(database) > 0:

    print(
        f"Embedding shape  : "
        f"{database[0]['embedding'].shape}"
    )

print(
    f"\nDatabase saved to:"
)

print(
    OUTPUT_DATABASE
)