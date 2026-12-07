# ConFus-Net: Execution and Experimental Reproducibility Guide

This guide provides step-by-step instructions for configuring, training, and evaluating ConFus-Net on the Fashion-IQ, CIRR, and Fashion-200K datasets. The current version covers environment setup and offline knowledge base generation.

## Phase 0 : Environment Setup and Dependencies

### Step 0.1: Create a Python Environment

From the source code directory, execute:

``` bash
python -m venv env
source env/bin/activate
```

### Step 0.2: Install Dependencies

Install PyTorch and torchvision according to the CUDA configuration of your system:

https://pytorch.org/get-started/locally/

Install the required Python libraries:

``` bash
pip install numpy pillow requests tqdm faiss-cpu
```

Install OpenAI CLIP:

``` bash
pip install git+https://github.com/openai/CLIP.git
```

Ensure that the provided `data_utils.py` file is accessible to the knowledge base generation scripts.

### Step 0.3: Verify CUDA Availability

``` bash
python -c "import torch; print(torch.cuda.is_available())"
```

Expected output for GPU execution: `True`.

The framework uses the CLIP RN50x4 backbone for Stage-1 and Stage-2 training.

## Phase 1 : Offline Knowledge Base Generation for the KES Module

The Knowledge Embedded Stream (KES) uses a subset of 500,000 image-caption records sampled from the Conceptual Captions (CC3M) dataset as an external knowledge source.

### Step 1.1: Download CC3M Annotations

Download the original training annotations from the official dataset repository:

https://github.com/google-research-datasets/conceptual-captions

Place the annotation file in the CC3M directory using the filename `Train_GCC-training.tsv`.

The supplied scripts use `/home/ikhlaq/CIR_Project/CC3M` as the CC3M directory. Replace this path with your local absolute path in all four scripts (both `input_file` and `output_file` in `sample_cc3m.py`, and `CC3M_DIR` in the other three scripts).

Run the following commands from the directory containing the source scripts, using their original filenames.

### Step 1.2: Generate a Subset of 500,000 Image-Concept Pairs

**Source file:** `sample_cc3m.py`

**Input:** `CC3M/Train_GCC-training.tsv`

``` bash
python sample_cc3m.py
```

**Output:** `CC3M/cc3m_500000.tsv`

### Step 1.3: Download the Corresponding Images

**Source file:** `download_cc3m_images.py`

**Input:** `CC3M/cc3m_500000.tsv`

``` bash
python download_cc3m_images.py
```

**Outputs:**

- `CC3M/images/`
- `CC3M/metadata.csv`
- `CC3M/failed_urls.txt` (if downloads fail)

Use an empty images directory for a fresh download. The script overwrites `metadata.csv` and skips existing images; rerunning it against existing images can therefore omit their metadata. Retain the original images and matching metadata together when available.

### Step 1.4: Generate the CLIP Image Embedding Database

**Source file:** `build_cc3m_database.py`

**Inputs:** `CC3M/images/` and `CC3M/metadata.csv`

**Configuration:** CLIP RN50x4, TargetPad ratio 1.25.

``` bash
python build_cc3m_database.py
```

**Output:** `CC3M/cc3m_500000_database.pt`

The script generates normalized image embeddings and stores them with their associated metadata. Check the reported successful and skipped counts; unavailable or invalid images may reduce the final database size below 500,000.

### Step 1.5: Build the FAISS Index

**Source file:** `build_faiss_index.py`

**Input:** `CC3M/cc3m_500000_database.pt`

``` bash
python build_faiss_index.py
```

**Output:** `CC3M/cc3m_500000.index`

The script constructs a CPU FAISS `IndexFlatIP` index. 

## Phase 2 : KES Configuration and Initialization

### Step 2.1: Configure KES Source Files

Ensure that the following source files are available in the source code directory:

- `kes.py`
- `retrieval.py`
- `reranking.py`
- `pic2word_mapping.py`

In `kes.py`, replace the `self.project_root` path with your local project directory.

### Step 2.2: Configure the Pretrained Pic2Word Model

Download the pretrained Pic2Word checkpoint from:

https://drive.google.com/file/d/1IxRi2Cj81RxMu0ViT4q4nkfyjbSHm1dF/view?usp=sharing

Save the checkpoint as:

Pic2Word/pic2word_model.pt

The checkpoint must contain both `state_dict` and `state_dict_img2text`. No additional Pic2Word training is required.

Place the compatible pretrained Pic2Word checkpoint at:

```text
Pic2Word/pic2word_model.pt
```

### Step 2.3: Configure the Pretrained CrossFormer Model

The pretrained cross-attention weights originate from the KEDs framework (CVPR 2024).

https://huggingface.co/LionheartzzZ/KEDs/tree/main

Place the compatible CrossFormer checkpoint used in ConFus-Net at:

```text
KEDS/crossformer_checkpoint.pt
```

The checkpoint must contain pretrained weights for both CrossFormer branches (`retrieval_fuse` and `text_condition`).

### Step 2.4: Configure KES Paths

Update the paths in `clip_fine_tune.py` and `validate.py` according to your local project directory.
Ensure that the CC3M and Fashion-IQ image directory paths in `kes.py` are correctly configured.

### Step 2.5: KES Initialization

The KES module is automatically initialized during Stage-1 training and evaluation.


## Phase 3 : Stage-1 Training and Evaluation

### Step 3.1: Download and Configure the Datasets

Download the datasets from the following repositories.

**Fashion-IQ**

https://github.com/XiaoxiaoGuo/fashion-iq

The dataset loader requires PNG images and the corresponding caption and image-split JSON files for the `dress`, `shirt`, and `toptee` categories.

**CIRR**

https://cirr.cecs.anu.edu.au/

Place the downloaded images under `cirr_dataset/`, preserving the relative image paths specified in the image-split JSON files.

**Fashion-200K**

https://huggingface.co/datasets/Marqo/fashion200k

Preserve the relative image paths specified in the annotation files. The `labels/` directory must contain the training and test annotation files.

### Step 3.2: Configure Stage-1 Source Files

Ensure that the following source files are available in the source code directory:

- `clip_fine_tune.py`
- `data_utils.py`
- `validate.py`
- `utils.py`
- `combiner.py`

In `data_utils.py`, configure `base_path` to point to the local project directory containing the Fashion-IQ and CIRR datasets.

Update the CC3M database, FAISS index, Pic2Word checkpoint and CrossFormer checkpoint paths in `clip_fine_tune.py` and `validate.py` as specified in Phase 2.

Ensure that the dataset directory names and relative image paths are consistent with those expected by `data_utils.py` and `kes.py`.

### Step 3.3: Configure Training Parameters

The Stage-1 training parameters are configured through the command-line arguments supported by `clip_fine_tune.py`.

### Step 3.4: Stage-1 Training

Execute the following command from the source code directory:

python clip_fine_tune.py \
    --dataset fashioniq \
    --clip-model-name RN50x4 \
    --encoder both \
    --num-epochs 300 \
    --learning-rate 2e-6 \
    --batch-size 32 \
    --validation-frequency 1 \
    --transform targetpad \
    --target-ratio 1.25 \
    --seed 42 \
    --save-training \
    --save-best \
    --api-key "" \
    --workspace ""


Set the `--dataset` argument according to the desired dataset

The training process automatically initializes KES and fine-tunes both CLIP encoders.

Retain the generated `saved_models/tuned_clip_best.pt` checkpoint for Stage-2 training.

## Phase 4 : Stage-2 Training and Evaluation

### Step 4.1: Configure Stage-2 Source Files

Ensure that the following Stage-2 source files are available in a separate source code directory:

- `combiner_train.py`
- `combiner.py`
- `data_utils.py`
- `validate.py`
- `utils.py`

Configure `base_path` and the Fashion-200K dataset path in `data_utils.py` according to your local project directory.

### Step 4.2: Configure Training Parameters

The Stage-2 training parameters are configured through the command-line arguments supported by `combiner_train.py`.

Provide the corresponding Stage-1 fine-tuned CLIP checkpoint using the `--clip-model-path` argument.

### Step 4.3: Stage-2 Training

Execute the following command from the Stage-2 source code directory:

python combiner_train.py \
    --dataset fashioniq \
    --clip-model-name RN50x4 \
    --clip-model-path "/path/to/tuned_clip_best.pt" \
    --projection-dim 2560 \
    --hidden-dim 5120 \
    --num-epochs 150 \
    --combiner-lr 2e-5 \
    --batch-size 32 \
    --clip-bs 32 \
    --validation-frequency 1 \
    --transform targetpad \
    --target-ratio 1.25 \
    --seed 42 \
    --save-training \
    --save-best \
    --api-key "" \
    --workspace ""

Set the `--dataset` argument to `fashioniq`, `cirr`, or `fashion200k` and provide the corresponding Stage-1 checkpoint.


**Note on Experimental Reproducibility:** The default random seed is 42 for both Stage-1 and Stage-2 training. To reproduce the seed-wise experimental results reported in the manuscript, repeat both training stages using seeds 123 and 456 by modifying the `--seed` argument in the respective execution commands.

## Code Attribution and Licensing
The Combiner implementation employed in ConFus-Net is adapted from the CLIP4CIR framework introduced by Baldrati et al. (2022).
- Original repository: https://github.com/ABaldrati/CLIP4Cir
- License: MIT License


