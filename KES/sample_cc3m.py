import random

input_file = "/home/ikhlaq/CIR_Project/CC3M/Train_GCC-training.tsv"
output_file = "/home/ikhlaq/CIR_Project/CC3M/cc3m_500000.tsv"

sample_size = 500000

print("Reading CC3M annotations...")

with open(input_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

print(f"Total entries: {len(lines)}")

sampled_lines = random.sample(lines, sample_size)

with open(output_file, "w", encoding="utf-8") as f:
    f.writelines(sampled_lines)

print(f"Saved {sample_size} samples to {output_file}")