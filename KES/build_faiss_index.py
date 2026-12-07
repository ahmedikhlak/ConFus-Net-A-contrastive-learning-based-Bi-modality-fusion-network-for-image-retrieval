import torch
import faiss
import numpy as np
import os

CC3M_DIR = "/home/ikhlaq/CIR_Project/CC3M"

DATABASE_FILE = os.path.join(
    CC3M_DIR,
    "cc3m_500000_database.pt"
)

INDEX_FILE = os.path.join(
    CC3M_DIR,
    "cc3m_500000.index"
)

print("Loading database...")

database = torch.load(
    DATABASE_FILE
)

embeddings = []

for item in database:

    emb = item["embedding"]

    emb = emb.squeeze(0).numpy()

    embeddings.append(emb)

embeddings = np.array(
    embeddings
).astype("float32")

print(
    f"Embedding Matrix Shape: {embeddings.shape}"
)

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(
    dimension
)

index.add(
    embeddings
)

faiss.write_index(
    index,
    INDEX_FILE
)

print(
    f"FAISS index saved:\n{INDEX_FILE}"
)

print(
    f"Total vectors indexed: {index.ntotal}"
)
