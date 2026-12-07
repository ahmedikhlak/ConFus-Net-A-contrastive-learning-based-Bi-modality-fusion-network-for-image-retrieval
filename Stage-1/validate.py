import multiprocessing
from argparse import ArgumentParser
from operator import itemgetter
from pathlib import Path
from statistics import mean
from typing import List, Tuple
from kes import KES
import PIL.Image

import clip
import numpy as np
import torch
import torch.nn.functional as F
from clip.model import CLIP
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch import nn

from data_utils import (
    base_path,
    squarepad_transform,
    targetpad_transform,
    CIRRDataset,
    FashionIQDataset,
    Fashion200KDataset
)
from combiner import Combiner
from utils import extract_index_features, collate_fn, element_wise_sum, device


def compute_fiq_val_metrics(relative_val_dataset: FashionIQDataset, clip_model: CLIP,
                            index_features: torch.tensor, index_names: List[str],
                            combining_function: callable, kes: KES,
                            kes_fusion_projection: nn.Module, preprocess: callable) -> Tuple[float, float]:
    """
    Compute validation metrics on FashionIQ dataset
    :param relative_val_dataset: FashionIQ validation dataset in relative mode
    :param clip_model: CLIP model
    :param index_features: validation index features
    :param index_names: validation index names
    :param combining_function: function which takes as input (image_features, text_features) and outputs the combined
                            features
    :return: the computed validation metrics
    """

    # Generate predictions
)
    predicted_features, target_names = generate_fiq_val_predictions(
        clip_model, relative_val_dataset,
        combining_function, index_names, index_features,
        kes, kes_fusion_projection, preprocess)

    print(
        f"Compute FashionIQ {relative_val_dataset.dress_types} validation metrics")

    # Normalize the index features
    index_features = F.normalize(index_features, dim=-1).float()

    # Compute the distances and sort the results
    distances = 1 - predicted_features @ index_features.T
    sorted_indices = torch.argsort(distances, dim=-1).cpu()
    sorted_index_names = np.array(index_names)[sorted_indices]

    # Compute the ground-truth labels wrt the predictions
    labels = torch.tensor(
        sorted_index_names == np.repeat(np.array(target_names), len(index_names)).reshape(len(target_names), -1))
    assert torch.equal(torch.sum(labels, dim=-1).int(),
                       torch.ones(len(target_names)).int())

    # Compute the metrics
    recall_at10 = (torch.sum(labels[:, :10]) / len(labels)).item() * 100
    recall_at50 = (torch.sum(labels[:, :50]) / len(labels)).item() * 100

    return recall_at10, recall_at50


def generate_fiq_val_predictions(clip_model: CLIP, relative_val_dataset: FashionIQDataset,
                                 combining_function: callable, index_names: List[str],
                                 index_features: torch.tensor, kes: KES,
                                 kes_fusion_projection: nn.Module,
                                 preprocess: callable) -> Tuple[torch.tensor, List[str]]:
    """
    Compute FashionIQ predictions on the validation set using KES
    """

    print(
        f"Compute FashionIQ {relative_val_dataset.dress_types} validation predictions")


    relative_val_loader = DataLoader(
        dataset=relative_val_dataset,
        batch_size=4,
        num_workers=min(4, multiprocessing.cpu_count()),
        pin_memory=True,
        collate_fn=collate_fn,
        shuffle=False
    )


    # Get a mapping from index names to index features
    name_to_feat = dict(zip(index_names, index_features))

    # Initialize predicted features and target names
    predicted_features = torch.empty(
        (0, clip_model.visual.output_dim)
    ).to(device, non_blocking=True)

    target_names = []

    for reference_names, batch_target_names, captions in tqdm(relative_val_loader):

        # Concatenate the captions in a deterministic way
        flattened_captions: list = np.array(captions).T.flatten().tolist()

        input_captions = [
            f"{flattened_captions[i].strip('.?, ').capitalize()} and "
            f"{flattened_captions[i + 1].strip('.?, ')}"
            for i in range(0, len(flattened_captions), 2)
        ]

        text_inputs = clip.tokenize(
            input_captions,
            context_length=77
        ).to(device, non_blocking=True)

        # Load the reference images required by KES
        reference_images = []

        for reference_name in reference_names:

            reference_image_path = (
                base_path
                / 'fashionIQ_dataset'
                / 'images_png'
                / f"{reference_name}.png"
            )


            with PIL.Image.open(reference_image_path) as image:
                reference_image = preprocess(image.convert("RGB")
            )


            reference_images.append(reference_image)

        reference_images = torch.stack(reference_images).to(
            device, non_blocking=True
        )

        # Compute the predicted features
        with torch.no_grad():

            # Original CLIP caption representation
            caption_features = clip_model.encode_text(text_inputs)

            # KES concept representation
            enriched_captions = kes(
                reference_images,
                reference_names
            )

            # Concatenate KES concept and original caption
            enriched_text_features = kes_fusion_projection(
                torch.cat(
                    [enriched_captions, caption_features],
                    dim=-1
                )
            )

            # Retrieve reference image features from the index
            if len(reference_names) == 1:
                reference_image_features = itemgetter(
                    *reference_names
                )(name_to_feat).unsqueeze(0)
            else:
                reference_image_features = torch.stack(
                    itemgetter(*reference_names)(name_to_feat)
                )

            # Combine reference image and enriched text
            batch_predicted_features = combining_function(
                reference_image_features,
                enriched_text_features
            )

        predicted_features = torch.vstack(
            (
                predicted_features,
                F.normalize(batch_predicted_features, dim=-1)
            )
        )

        target_names.extend(batch_target_names)

    return predicted_features, target_names



def fashioniq_val_retrieval(
        dress_type: str,
        combining_function: callable,
        clip_model: CLIP,
        preprocess: callable,
        kes: KES,
        kes_fusion_projection: nn.Module):
    """
    Perform retrieval on FashionIQ validation set computing the metrics. To combine the features the `combining_function`
    is used
    :param dress_type: FashionIQ category on which perform the retrieval
    :param combining_function:function which takes as input (image_features, text_features) and outputs the combined
                            features
    :param clip_model: CLIP model
    :param preprocess: preprocess pipeline
    """

    clip_model = clip_model.float().eval()

    # Define the validation datasets and extract the index features
    classic_val_dataset = FashionIQDataset(
        'val', [dress_type], 'classic', preprocess)
    index_features, index_names = extract_index_features(
        classic_val_dataset, clip_model)
    relative_val_dataset = FashionIQDataset(
        'val', [dress_type], 'relative', preprocess)


    return compute_fiq_val_metrics(
        relative_val_dataset,
        clip_model,
        index_features,
        index_names,
        combining_function,
        kes,
        kes_fusion_projection,
        preprocess
    )


def compute_cirr_val_metrics(relative_val_dataset: CIRRDataset,clip_model: CLIP,index_features: torch.Tensor,
    index_names: List[str], combining_function: callable,kes: KES,kes_fusion_projection: nn.Module,preprocess: callable
) -> Tuple[float, float, float, float, float, float, float]:
    """
    Compute validation metrics on CIRR dataset
    :param relative_val_dataset: CIRR validation dataset in relative mode
    :param clip_model: CLIP model
    :param index_features: validation index features
    :param index_names: validation index names
    :param combining_function: function which takes as input (image_features, text_features) and outputs the combined
                            features
    :return: the computed validation metrics
    """
    # Generate predictions

    predicted_features, reference_names, target_names, group_members = (
    generate_cirr_val_predictions(
            clip_model,
            relative_val_dataset,
            combining_function,
            index_names,
            index_features,
            kes,
            kes_fusion_projection,
            preprocess
        )
    )   

    print("Compute CIRR validation metrics")

    # Normalize the index features
    index_features = F.normalize(index_features, dim=-1).float()

    # Compute the distances and sort the results
    distances = 1 - predicted_features @ index_features.T
    sorted_indices = torch.argsort(distances, dim=-1).cpu()
    sorted_index_names = np.array(index_names)[sorted_indices]

    # Delete the reference image from the results
    reference_mask = torch.tensor(
        sorted_index_names != np.repeat(np.array(reference_names), len(index_names)).reshape(len(target_names), -1))
    sorted_index_names = sorted_index_names[reference_mask].reshape(sorted_index_names.shape[0],
                                                                    sorted_index_names.shape[1] - 1)
    # Compute the ground-truth labels wrt the predictions
    labels = torch.tensor(
        sorted_index_names == np.repeat(np.array(target_names), len(index_names) - 1).reshape(len(target_names), -1))

    # Compute the subset predictions and ground-truth labels
    group_members = np.array(group_members)
    group_mask = (sorted_index_names[..., None] ==
                  group_members[:, None, :]).sum(-1).astype(bool)
    group_labels = labels[group_mask].reshape(labels.shape[0], -1)

    assert torch.equal(torch.sum(labels, dim=-1).int(),
                       torch.ones(len(target_names)).int())
    assert torch.equal(torch.sum(group_labels, dim=-1).int(),
                       torch.ones(len(target_names)).int())

    # Compute the metrics
    recall_at1 = (torch.sum(labels[:, :1]) / len(labels)).item() * 100
    recall_at5 = (torch.sum(labels[:, :5]) / len(labels)).item() * 100
    recall_at10 = (torch.sum(labels[:, :10]) / len(labels)).item() * 100
    recall_at50 = (torch.sum(labels[:, :50]) / len(labels)).item() * 100
    group_recall_at1 = (
        torch.sum(group_labels[:, :1]) / len(group_labels)).item() * 100
    group_recall_at2 = (
        torch.sum(group_labels[:, :2]) / len(group_labels)).item() * 100
    group_recall_at3 = (
        torch.sum(group_labels[:, :3]) / len(group_labels)).item() * 100

    return group_recall_at1, group_recall_at2, group_recall_at3, recall_at1, recall_at5, recall_at10, recall_at50


def generate_cirr_val_predictions(
    clip_model: CLIP,
    relative_val_dataset: CIRRDataset,
    combining_function: callable,
    index_names: List[str],
    index_features: torch.Tensor,
    kes: KES,
    kes_fusion_projection: nn.Module,
    preprocess: callable
) -> Tuple[torch.Tensor, List[str], List[str], List[List[str]]]:
    """
    Compute CIRR predictions on the validation set
    :param clip_model: CLIP model
    :param relative_val_dataset: CIRR validation dataset in relative mode
    :param combining_function: function which takes as input (image_features, text_features) and outputs the combined
                            features
    :param index_features: validation index features
    :param index_names: validation index names
    :return: predicted features, reference names, target names and group members
    """
    # print("Compute CIRR validation predictions")
    
    print("Compute CIRR validation predictions")

    relative_val_loader = DataLoader(
        dataset=relative_val_dataset,
        batch_size=4,
        num_workers=min(4, multiprocessing.cpu_count()),
        pin_memory=True,
        collate_fn=collate_fn,
        shuffle=False
    )

    

    # Get a mapping from index names to index features
    name_to_feat = dict(zip(index_names, index_features))

    # Initialize predicted features, target_names, group_members and reference_names
    predicted_features = torch.empty(
        (0, clip_model.visual.output_dim)).to(device, non_blocking=True)
    target_names = []
    group_members = []
    reference_names = []

   
    
    # Generate CIRR validation predictions using CLIP + KES
    for batch_reference_names, batch_target_names, captions, batch_group_members in tqdm(
            relative_val_loader):

        # Step 1: Tokenize CIRR relative captions
        text_inputs = clip.tokenize(
            captions,
            context_length=77,
            truncate=True
        ).to(device, non_blocking=True)

        batch_group_members = np.array(
            batch_group_members
        ).T.tolist()

        # Step 2: Resolve CIRR reference image paths
        reference_image_paths = [
            base_path
            / "cirr_dataset"
            / relative_val_dataset.name_to_relpath[name]
            for name in batch_reference_names
        ]

        # Step 3: Load reference images for KES
        reference_images = []

        for image_path in reference_image_paths:
            with PIL.Image.open(image_path) as image:
                reference_images.append(
                    preprocess(image.convert("RGB"))
                )

        reference_images = torch.stack(
            reference_images
        ).to(device, non_blocking=True)

        # Step 4: Generate CLIP + KES features
        with torch.no_grad():

            # Original CLIP caption features
            caption_features = clip_model.encode_text(
                text_inputs
            )

            # Knowledge Embedded Stream features
            enriched_captions = kes(
                reference_images,
                batch_reference_names,
                reference_image_paths=reference_image_paths
            )

            # Fuse KES and CLIP caption representations
            enriched_text_features = kes_fusion_projection(
                torch.cat(
                    [enriched_captions, caption_features],
                    dim=-1
                )
            )

            # Retrieve reference features from CIRR index
            reference_image_features = torch.stack([
                name_to_feat[name]
                for name in batch_reference_names
            ])

            # Compose reference image and enriched text
            batch_predicted_features = combining_function(
                reference_image_features,
                enriched_text_features
            )

        # Step 5: Store normalized predictions
        predicted_features = torch.vstack(
            (
                predicted_features,
                F.normalize(
                    batch_predicted_features,
                    dim=-1
                )
            )
        )

        target_names.extend(batch_target_names)
        group_members.extend(batch_group_members)
        reference_names.extend(batch_reference_names)

    return predicted_features, reference_names, target_names, group_members


def cirr_val_retrieval(
    combining_function: callable,
    clip_model: CLIP,
    preprocess: callable,
    kes: KES,
    kes_fusion_projection: nn.Module
):

    """
    Perform retrieval on CIRR validation set computing the metrics. To combine the features the `combining_function`
    is used
    :param combining_function: function which takes as input (image_features, text_features) and outputs the combined
                            features
    :param clip_model: CLIP model
    :param preprocess: preprocess pipeline
    """

    clip_model = clip_model.float().eval()

    # Define the validation datasets and extract the index features
    classic_val_dataset = CIRRDataset('val', 'classic', preprocess)
    index_features, index_names = extract_index_features(
        classic_val_dataset, clip_model)
    relative_val_dataset = CIRRDataset('val', 'relative', preprocess)
 
    return compute_cirr_val_metrics(
        relative_val_dataset,
        clip_model,
        index_features,
        index_names,
        combining_function,
        kes,
        kes_fusion_projection,
        preprocess
    )


@torch.no_grad()
def fashion200k_val_retrieval(
    combining_function,
    clip_model,
    preprocess,
    kes,
    kes_fusion_projection,
    batch_size=4,
    query_chunk_size=32
):
    """
    Fashion200K caption-based Recall@K evaluation.

    Returns:
        Dictionary containing Recall@1, 5, 10, 50, 100.

    Uses the Fashion200K test split and test_queries.txt.
    """

    print("\nStarting Fashion200K validation...")

    clip_model.eval()
    kes.eval()
    kes_fusion_projection.eval()

    # 1. Initialize Fashion200K datasets
    
    relative_dataset = Fashion200KDataset(
        split="test",
        mode="relative",
        preprocess=preprocess
    )

    classic_dataset = Fashion200KDataset(
        split="test",
        mode="classic",
        preprocess=preprocess
    )

    
    # 2. Extract gallery image features
    
    gallery_loader = DataLoader(
        classic_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    gallery_features = []
    gallery_names = []

    print("Extracting Fashion200K gallery features...")

    for names, images in tqdm(gallery_loader):

        images = images.to(device, non_blocking=True)

        features = clip_model.encode_image(images)

        features = F.normalize(
            features.float(),
            dim=-1
        )

        gallery_features.append(features.cpu())
        gallery_names.extend(names)

    gallery_features = torch.cat(
        gallery_features,
        dim=0
    )

    name_to_index = {
        name: idx
        for idx, name in enumerate(gallery_names)
    }

    gallery_captions = [
        classic_dataset.imgs[
            classic_dataset.name_to_index[name]
        ]["caption"]
        for name in gallery_names
    ]

    print("Gallery images:", len(gallery_names))

    
    # 3. Prepare Fashion200K test queries
    
    relative_loader = DataLoader(
        relative_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    query_features = []
    target_captions = []
    reference_names_all = []

    print("Generating Fashion200K query features...")

    for (
        reference_names,
        batch_target_captions,
        modifications
    ) in tqdm(relative_loader):

        # Load reference images for KES
        reference_images = []

        for reference_name in reference_names:

            reference_path = (
                relative_dataset.dataset_path
                / reference_name
            )

            with PIL.Image.open(reference_path) as image:
                reference_images.append(
                    preprocess(image.convert("RGB"))
                )

        reference_images = torch.stack(
            reference_images
        ).to(device, non_blocking=True)

        # CLIP text encoding
        text_inputs = clip.tokenize(
            list(modifications),
            context_length=77,
            truncate=True
        ).to(device)

        reference_features = (
            clip_model.encode_image(reference_images)
        )

        caption_features = (
            clip_model.encode_text(text_inputs)
        )

        # KES knowledge enrichment
        reference_image_paths = [
            str(relative_dataset.dataset_path / name)
            for name in reference_names
        ]

        enriched_captions = kes(
            reference_images,
            reference_names,
            reference_image_paths=reference_image_paths
        )

        # Fuse KES and CLIP text features
        enriched_text_features = (
            kes_fusion_projection(
                torch.cat(
                    [
                        enriched_captions,
                        caption_features
                    ],
                    dim=-1
                )
            )
        )

        # Compose reference image and text
        predicted_features = combining_function(
            reference_features,
            enriched_text_features
        )

        predicted_features = F.normalize(
            predicted_features.float(),
            dim=-1
        )

        query_features.append(
            predicted_features.cpu()
        )

        target_captions.extend(batch_target_captions)
        reference_names_all.extend(reference_names)

    query_features = torch.cat(
        query_features,
        dim=0
    )

    print("Test queries:", len(query_features))

    
    # 4. Calculate caption-based Recall@K
    
    recall_levels = (1, 5, 10, 50, 100)

    correct = {
        k: 0 for k in recall_levels
    }

    total_queries = len(query_features)

    if total_queries == 0:
        raise ValueError("No Fashion200K test queries")

    max_k = min(
        max(recall_levels),
        len(gallery_names) - 1
    )

    if max_k < 1:
        raise ValueError("Gallery is too small")

    gallery_features = gallery_features.to(device)

    # Process query similarities in chunks
    for start in tqdm(
        range(0, total_queries, query_chunk_size),
        desc="Computing Fashion200K Recall"
    ):

        end = min(
            start + query_chunk_size,
            total_queries
        )

        batch_queries = query_features[
            start:end
        ].to(device)

        similarities = (
            batch_queries @ gallery_features.T
        )

        # Exclude each reference image
        for row, reference_name in enumerate(
            reference_names_all[start:end]
        ):
            reference_idx = name_to_index[
                reference_name
            ]

            similarities[row, reference_idx] = (
                -float("inf")
            )

        # Retrieve top-ranked images
        top_indices = similarities.topk(
            k=max_k,
            dim=-1
        ).indices.cpu().tolist()

        # Compare retrieved captions with target
        for row, indices in enumerate(top_indices):

            target_caption = target_captions[
                start + row
            ]

            ranked_captions = [
                gallery_captions[idx]
                for idx in indices
            ]

            for k in recall_levels:
                effective_k = min(k, max_k)

                if target_caption in ranked_captions[
                    :effective_k
                ]:
                    correct[k] += 1

    
    # 5. Return Recall@K percentages
    
    metrics = {}

    for k in recall_levels:
        metrics[f"recall_at{k}"] = (
            100.0 * correct[k] / total_queries
        )

    print("\nFashion200K Validation Results")
    print("--------------------------------")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.2f}%")

    return metrics


def main():
    parser = ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset: CIRR, FashionIQ, or Fashion200K")

    parser.add_argument("--combining-function", type=str, required=True,
                        help="Which combining function use, should be in ['combiner', 'sum']")
    parser.add_argument("--combiner-path", type=Path,
                        help="path to trained Combiner")
    parser.add_argument("--projection-dim", default=640 * 4,
                        type=int, help='Combiner projection dim')
    parser.add_argument("--hidden-dim", default=640 * 8,
                        type=int, help="Combiner hidden dim")
    parser.add_argument("--clip-model-name", default="RN50x4",
                        type=str, help="CLIP model to use, e.g 'RN50', 'RN50x4'")
    parser.add_argument("--clip-model-path", type=Path,
                        help="Path to the fine-tuned CLIP model")
    parser.add_argument("--target-ratio", default=1.25,
                        type=float, help="TargetPad target ratio")
    parser.add_argument("--transform", default="targetpad", type=str,
                        help="Preprocess pipeline, should be in ['clip', 'squarepad', 'targetpad'] ")

    args = parser.parse_args()

    clip_model, clip_preprocess = clip.load(
        args.clip_model_name, device=device, jit=False)
    input_dim = clip_model.visual.input_resolution
    feature_dim = clip_model.visual.output_dim

    saved_state_dict = None

    if args.clip_model_path:
        print("Trying to load the CLIP model")

        saved_state_dict = torch.load(
            args.clip_model_path,
            map_location=device,
            weights_only=True
        )

        clip_model.load_state_dict(
            saved_state_dict["CLIP"]
        )

        print("CLIP model loaded successfully")
    
    # Ensure CLIP uses float32 before KES initialization
    clip_model.float().eval()


    if args.transform == 'targetpad':
        print('Target pad preprocess pipeline is used')
        preprocess = targetpad_transform(args.target_ratio, input_dim)
    elif args.transform == 'squarepad':
        print('Square pad preprocess pipeline is used')
        preprocess = squarepad_transform(input_dim)
    else:
        print('CLIP default preprocess pipeline is used')
        preprocess = clip_preprocess

    if args.combining_function.lower() == 'sum':
        if args.combiner_path:
            print("Be careful, you are using the element-wise sum as combining_function but you have also passed a path"
                  " to a trained Combiner. Such Combiner will not be used")
        combining_function = element_wise_sum
    elif args.combining_function.lower() == 'combiner':
        combiner = Combiner(feature_dim, args.projection_dim,
                            args.hidden_dim).to(device, non_blocking=True)
        state_dict = torch.load(args.combiner_path, map_location=device)
        combiner.load_state_dict(state_dict["Combiner"])
        combiner.eval()
        combining_function = combiner.combine_features
    else:
        raise ValueError("combiner_path should be in ['sum', 'combiner']")

    # CONFUS-NET STAGE-1: SHARED KES CHECKPOINT RESTORATION
    
    if args.dataset.lower() in ('cirr', 'fashioniq', 'fashion200k'):

        if saved_state_dict is None:
            raise ValueError(
                "ConFus-Net Stage-1 validation requires "
                "a trained checkpoint via --clip-model-path."
            )

        # KES configuration
        cc3m_faiss_index_path = (
            "/home/ikhlaq/CIR_Project/CC3M/cc3m_500000.index"
        )

        cc3m_database_path = (
            "/home/ikhlaq/CIR_Project/CC3M/cc3m_500000_database.pt"
        )

        pic2word_checkpoint_path = (
            "/home/ikhlaq/CIR_Project/Pic2Word/pic2word_model.pt"
        )

        crossformer_checkpoint_path = (
            "/home/ikhlaq/CIR_Project/KEDS/crossformer_checkpoint.pt"
        )

        # Load CC3M database
        cc3m_database = torch.load(
            cc3m_database_path,
            map_location="cpu",
            weights_only=False
        )

        # Initialize Knowledge Embedded Stream
        kes = KES(
            clip_model=clip_model,
            faiss_index_path=cc3m_faiss_index_path,
            database=cc3m_database,
            device=device,
            pic2word_checkpoint_path=pic2word_checkpoint_path,
            crossformer_checkpoint_path=crossformer_checkpoint_path
        )

        # Initialize Stage-1 fusion projection
        kes_fusion_projection = nn.Linear(
            768 + clip_model.visual.output_dim,
            clip_model.visual.output_dim
        ).to(device)

        # Verify required checkpoint components
        required_keys = (
            "kes_fusion_projection",
            "retrieval_fuse",
            "text_condition",
            "kes_projection"
        )

        for key in required_keys:
            if key not in saved_state_dict:
                raise KeyError(
                    f"Checkpoint missing component: {key}"
                )

        # Restore trained KES components
        kes_fusion_projection.load_state_dict(
            saved_state_dict["kes_fusion_projection"]
        )

        kes.retrieval_fuse.load_state_dict(
            saved_state_dict["retrieval_fuse"]
        )

        kes.text_condition.load_state_dict(
            saved_state_dict["text_condition"]
        )

        kes.kes_projection.load_state_dict(
            saved_state_dict["kes_projection"]
        )

        # Evaluation mode
        clip_model.eval()
        kes.eval()
        kes_fusion_projection.eval()

        print(
            "ConFus-Net Stage-1 weights restored successfully"
        )

    if args.dataset.lower() == 'cirr':
        group_recall_at1, group_recall_at2, group_recall_at3, recall_at1, recall_at5, recall_at10, recall_at50 = \
            cirr_val_retrieval(
                combining_function,
                clip_model,
                preprocess,
                kes,
                kes_fusion_projection
            )

        print(f"{group_recall_at1 = }")
        print(f"{group_recall_at2 = }")
        print(f"{group_recall_at3 = }")
        print(f"{recall_at1 = }")
        print(f"{recall_at5 = }")
        print(f"{recall_at10 = }")
        print(f"{recall_at50 = }")

    elif args.dataset.lower() == 'fashioniq':

        average_recall10_list = []
        average_recall50_list = []

        
        shirt_recallat10, shirt_recallat50 = fashioniq_val_retrieval(
            'shirt',
            combining_function,
            clip_model,
            preprocess,
            kes,
            kes_fusion_projection
        )
        average_recall10_list.append(shirt_recallat10)
        average_recall50_list.append(shirt_recallat50)

        dress_recallat10, dress_recallat50 = fashioniq_val_retrieval(
            'dress',
            combining_function,
            clip_model,
            preprocess,
            kes,
            kes_fusion_projection
        )
        average_recall10_list.append(dress_recallat10)
        average_recall50_list.append(dress_recallat50)

        
        toptee_recallat10, toptee_recallat50 = fashioniq_val_retrieval(
            'toptee',
            combining_function,
            clip_model,
            preprocess,
            kes,
            kes_fusion_projection
        )
        average_recall10_list.append(toptee_recallat10)
        average_recall50_list.append(toptee_recallat50)

        print(f"\n{shirt_recallat10 = }")
        print(f"{shirt_recallat50 = }")

        print(f"{dress_recallat10 = }")
        print(f"{dress_recallat50 = }")

        print(f"{toptee_recallat10 = }")
        print(f"{toptee_recallat50 = }")

        print(f"average recall10 = {mean(average_recall10_list)}")
        print(f"average recall50 = {mean(average_recall50_list)}")
    elif args.dataset.lower() == 'fashion200k':

        metrics = fashion200k_val_retrieval(
            combining_function=combining_function,
            clip_model=clip_model,
            preprocess=preprocess,
            kes=kes,
            kes_fusion_projection=kes_fusion_projection,
            batch_size=4,
            query_chunk_size=32
        )

        print("\nFashion200K Recall@K Summary")
        
        for k in (1, 5, 10, 50, 100):
            print(
                f"Recall@{k}: "
                f"{metrics[f'recall_at{k}']:.2f}%"
            )
    else:
        raise ValueError(
    "Dataset should be CIRR, FashionIQ, or Fashion200K"
        )


if __name__ == '__main__':
    main()
