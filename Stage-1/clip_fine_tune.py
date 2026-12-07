# use import for Importing the whole library/module and from to get the specific module
# import of built in libraries, modules
from comet_ml import Experiment
import json
# The multiprocessing module allows you to run multiple tasks in parallel by creating separate processes, each with its own Python interpreter and memory space.
import multiprocessing
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from statistics import mean, geometric_mean, harmonic_mean
from typing import List
import clip
import random
import numpy as np
import pandas as pd
import torch
# Import the functional API of PyTorch's neural network module
# This allows you to use many common neural network functions such as relu(), softmax, sigmoid etc... conveniently.
import torch.nn.functional as F
from torch import optim, nn
from torch.utils.data import DataLoader
# The tqdm module is a Python library that creates progress bars for loops and long-running operations.abc
from tqdm import tqdm
#  import customized libraries, modules
from data_utils import (
    base_path,
    squarepad_transform,
    targetpad_transform,
    CIRRDataset,
    FashionIQDataset,
    Fashion200KDataset
)
from utils import collate_fn, update_train_running_results, set_train_bar_description, extract_index_features, \
    save_model, generate_randomized_fiq_caption, element_wise_sum, device
from validate import (
    compute_cirr_val_metrics,
    compute_fiq_val_metrics,
    fashion200k_val_retrieval
)
from kes import KES

def set_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(f"Stage-1 random seed initialized: {seed}")

def clip_finetune_fiq(train_dress_types: List[str], val_dress_types: List[str],
                      num_epochs: int, clip_model_name: str, learning_rate: float, batch_size: int,
                      validation_frequency: int, transform: str, save_training: bool, encoder: str, save_best: bool,
                      **kwargs):
    """
    Fine-tune CLIP on the FashionIQ dataset using as combining function the image-text element-wise sum
    :param train_dress_types: FashionIQ categories to train on
    :param val_dress_types: FashionIQ categories to validate on
    :param num_epochs: number of epochs
    :param clip_model_name: CLIP model you want to use: "RN50", "RN101", "RN50x4"...
    :param learning_rate: fine-tuning leanring rate
    :param batch_size: batch size
    :param validation_frequency: validation frequency expressed in epoch
    :param transform: preprocess transform you want to use. Should be in ['clip', 'squarepad', 'targetpad']. When
                targetpad is also required to provide `target_ratio` kwarg.
    :param save_training: when True save the weights of the fine-tuned CLIP model
    :param encoder: which CLIP encoder to fine-tune, should be in ['both', 'text', 'image']
    :param save_best: when True save only the weights of the best CLIP model wrt the average_recall metric
    :param kwargs: if you use the `targetpad` transform you should prove `target_ratio` as kwarg
    """

    training_start = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    # Declares a variable named training_path that will hold a Path object (from Python's pathlib library)
    training_path: Path = Path(
        base_path / f"models/clip_finetuned_on_fiq_{clip_model_name}_{training_start}")
    training_path.mkdir(exist_ok=False, parents=True)

    # Save all the hyperparameters on a file
    with open(training_path / "training_hyperparameters.json", 'w+') as file:
        json.dump(training_hyper_params, file, sort_keys=True, indent=4)
    
    clip_model, clip_preprocess = clip.load(
        clip_model_name, device=device, jit=False
    )

    # Ensure float32 before KES initialization
    clip_model.float().eval()

    kes_fusion_projection = nn.Linear(
        768 + clip_model.visual.output_dim,
        clip_model.visual.output_dim
    ).to(device)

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

    
    # Initialize KES


    kes = KES(
        clip_model=clip_model,
        faiss_index_path=cc3m_faiss_index_path,
        database=cc3m_database,
        device=device,
        pic2word_checkpoint_path=pic2word_checkpoint_path,
        crossformer_checkpoint_path=crossformer_checkpoint_path
    )

    # # Initialize KES object using the same CLIP model
    
    if encoder == 'text':
        print('Only the CLIP text encoder will be fine-tuned')
        for param in clip_model.visual.parameters():
            param.requires_grad = False
    elif encoder == 'image':
        print('Only the CLIP image encoder will be fine-tuned')
        for param in clip_model.parameters():
            param.requires_grad = False            
        for param in clip_model.visual.parameters():
            param.requires_grad = True            
    elif encoder == 'both':
        print('Both CLIP encoders will be fine-tuned')
    else:
        raise ValueError(
            "encoder parameter should be in ['text', 'image', both']")

    # .float() - Ensures all model parameters are in float32 precision
    # .eval() - Disables Dropout and stabilizes BatchNorm layers
    clip_model.eval().float()
    input_dim = clip_model.visual.input_resolution

    if transform == "clip":
        preprocess = clip_preprocess
        print('CLIP default preprocess pipeline is used')
    elif transform == "squarepad":
        preprocess = squarepad_transform(input_dim)
        print('Square pad preprocess pipeline is used')
    elif transform == "targetpad":
        target_ratio = kwargs['target_ratio']
        preprocess = targetpad_transform(target_ratio, input_dim)
        print(f'Target pad with {target_ratio = } preprocess pipeline is used')
    else:
        raise ValueError(
            "Preprocess transform should be in ['clip', 'squarepad', 'targetpad']")

    # dictionary with key value pairs
    idx_to_dress_mapping = {}
    # lists or arrays
    relative_val_datasets = []
    classic_val_datasets = []

    # When fine-tuning only the text encoder we can precompute the index features since they do not change over
    # the epochs
    if encoder == 'text':
        index_features_list = []
        index_names_list = []

    # Define the train datasets
    # only relative mode is used in the training phase
    # it loads the training captions json data into list through the constructor in self.triplets: List[dict] = []
    # it also loads the images IDs to a list : self.image_names: list = []
    # all the categories triplets and images id aree kept in one object
    # one object having all the captions triplets and images ids
    relative_train_dataset = FashionIQDataset(
        'train', train_dress_types, 'relative', preprocess)
    relative_train_loader = DataLoader(dataset=relative_train_dataset, batch_size=batch_size,
                                       num_workers=multiprocessing.cpu_count(), pin_memory=False, collate_fn=collate_fn,
                                       drop_last=True, shuffle=True)

    # Define the validation datasets
    # 2 objects of relative_val_datasets with having inside three separate objects for dress, toptee and shirt
    for idx, dress_type in enumerate(val_dress_types):
        idx_to_dress_mapping[idx] = dress_type
        # it loads the training captions json data into list through the constructor : self.triplets: List[dict] = []
        # it also loads the images IDs to a list : self.image_names: list = []
        relative_val_dataset = FashionIQDataset(
            'val', [dress_type], 'relative', preprocess, )
        relative_val_datasets.append(relative_val_dataset)
        classic_val_dataset = FashionIQDataset(
            'val', [dress_type], 'classic', preprocess, )
        classic_val_datasets.append(classic_val_dataset)

        if encoder == 'text':
            index_features_and_names = extract_index_features(
                classic_val_dataset, clip_model)
            index_features_list.append(index_features_and_names[0])
            index_names_list.append(index_features_and_names[1])

    # combining function
    combining_function = element_wise_sum

    optimizer = optim.AdamW(
    [
            {
                'params': filter(
                    lambda p: p.requires_grad,
                    clip_model.parameters()
                ),
                'lr': learning_rate,
                'betas': (0.9, 0.999),
                'eps': 1e-7
            },
            {
                'params': kes_fusion_projection.parameters(),
                'lr': learning_rate,
                'betas': (0.9, 0.999),
                'eps': 1e-7
            },
            {
                'params': kes.retrieval_fuse.parameters(),
                'lr': learning_rate,
                'betas': (0.9, 0.999),
                'eps': 1e-7
            },
            {
                'params': kes.text_condition.parameters(),
                'lr': learning_rate,
                'betas': (0.9, 0.999),
                'eps': 1e-7
            },
            {
                'params': kes.kes_projection.parameters(),
                'lr': learning_rate,
                'betas': (0.9, 0.999),
                'eps': 1e-7
            }
    ]
)

    crossentropy_criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")
    # Define the optimizer, the loss and the grad scaler ends here
    # When save_best == True initialize the best result to zero
    if save_best:
        best_avg_recall = 0

    # Define dataframes for CSV logging
    training_log_frame = pd.DataFrame()
    validation_log_frame = pd.DataFrame()

    # Start with the training loop
    print('Training loop started')
    for epoch in range(num_epochs):
        with experiment.train():
            train_running_results = {
                'images_in_epoch': 0, 'accumulated_train_loss': 0}
            train_bar = tqdm(relative_train_loader, ncols=150)            
            for idx, (reference_images, target_images, captions, reference_names) in enumerate(train_bar):
                images_in_batch = reference_images.size(0)
                step = len(train_bar) * epoch + idx
                optimizer.zero_grad()
                reference_images = reference_images.to(
                    device, non_blocking=True)
                target_images = target_images.to(device, non_blocking=True)

                # Randomize the training caption in four way: (a) cap1 and cap2 (b) cap2 and cap1 (c) cap1 (d) cap2
                flattened_captions: list = np.array(
                    captions).T.flatten().tolist()
                
                captions = generate_randomized_fiq_caption(flattened_captions)
                
                enriched_captions = kes(reference_images, reference_names)
                text_inputs = clip.tokenize(captions, context_length=77, truncate=True).to(
                    device, non_blocking=True)

                # Extract the features, compute the logits and the loss                
                with torch.amp.autocast("cuda"):
                    reference_features = clip_model.encode_image(
                        reference_images)
                    
                    # Equation (4): Tq = O (+) Rc for the FashionIQ dataset
                    # O: KES knowledge-enhanced representation (enriched_captions).
                    # Rc: CLIP-encoded relative caption (caption_features).
                    # The fusion operator (+) is implemented as feature concatenation
                    # followed by a learnable projection into the CLIP feature space.
                    caption_features = clip_model.encode_text(text_inputs) 
                    enriched_text_features = kes_fusion_projection(
                        torch.cat([enriched_captions, caption_features], dim=-1))
                    # Equation (5): theta_q = Ei(Iq) + Et(Tq)
                    # Ei(Iq): reference_features from the CLIP image encoder.
                    # Et(Tq): enriched_text_features obtained through Equation (4).
                    # The combining_function is assigned to element_wise_sum.
                    # predicted_features represents the composed query embedding.
                    predicted_features = combining_function(
                        reference_features, enriched_text_features)


                    # Equation (6): Stage-1 Batch-wise Contrastive Learning Loss
                    # predicted_features: Composed query embeddings (theta_q^i)
                    # obtained through the image-text composition in Equation (5).

                    # target_features: CLIP-encoded target-image embeddings (theta_t^j),
                    # normalized to unit length.

                    # logits: Pairwise query-target similarity scores computed
                    # using matrix multiplication and a fixed scaling factor of 100
                    # (corresponding to temperature tau = 0.01).

                    # ground_truth: Diagonal indices identifying the matching
                    # query-target pairs within the training batch.

                    # crossentropy_criterion: Implements the batch-wise
                    # contrastive classification objective using cross-entropy.
                    target_features = F.normalize(
                        clip_model.encode_image(target_images))
                    # a matrix of 64x64 with highest score at diagnol
                    logits = 100 * predicted_features @ target_features.T
                    # guiding the loss function where the truth is i.e; at diagnol
                    ground_truth = torch.arange(
                        images_in_batch, dtype=torch.long, device=device)
                    loss = crossentropy_criterion(logits, ground_truth)

                # Backpropagate and update the weights
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                # step or batch wise logs are stored at comet
                experiment.log_metric(
                    'step_loss', loss.detach().cpu().item(), step=step)
                update_train_running_results(
                    train_running_results, loss, images_in_batch)
                set_train_bar_description(
                    train_bar, epoch, num_epochs, train_running_results)

            # Training logs are saved at epoch level at comet
            train_epoch_loss = float(
                train_running_results['accumulated_train_loss'] / train_running_results['images_in_epoch'])
            experiment.log_metric('epoch_loss', train_epoch_loss, epoch=epoch)

            # Training CSV logging
            training_log_frame = pd.concat(
                [training_log_frame,
                 pd.DataFrame(data={'epoch': epoch, 'train_epoch_loss': train_epoch_loss}, index=[0])])
            training_log_frame.to_csv(
                str(training_path / 'train_metrics.csv'), index=False)

        if epoch % validation_frequency == 0:
            with experiment.validate():
                recalls_at10 = []
                recalls_at50 = []

                # Compute and log validation metrics for each validation dataset (which corresponds to a different
                # FashionIQ category)
                for relative_val_dataset, classic_val_dataset, idx in zip(relative_val_datasets, classic_val_datasets,
                                                                          idx_to_dress_mapping):
                    print("Validation loop testing")                    
                    if encoder == 'text':
                        index_features, index_names = index_features_list[idx], index_names_list[idx]
                    else:
                        index_features, index_names = extract_index_features(
                            classic_val_dataset, clip_model)
                    
                    recall_at10, recall_at50 = compute_fiq_val_metrics(
                        relative_val_dataset,
                        clip_model,
                        index_features,
                        index_names,
                        combining_function,
                        kes,
                        kes_fusion_projection,
                        preprocess
                    )
                    recalls_at10.append(recall_at10)
                    recalls_at50.append(recall_at50)

                results_dict = {}
                for i in range(len(recalls_at10)):
                    results_dict[f'{idx_to_dress_mapping[i]}_recall_at10'] = recalls_at10[i]
                    results_dict[f'{idx_to_dress_mapping[i]}_recall_at50'] = recalls_at50[i]
                results_dict.update({
                    f'average_recall_at10': mean(recalls_at10),
                    f'average_recall_at50': mean(recalls_at50),
                    f'average_recall': (mean(recalls_at50) + mean(recalls_at10)) / 2
                })

                print(json.dumps(results_dict, indent=4))
                experiment.log_metrics(
                    results_dict,
                    epoch=epoch
                )

                # Validation CSV logging
                log_dict = {'epoch': epoch}
                log_dict.update(results_dict)
                validation_log_frame = pd.concat(
                    [validation_log_frame, pd.DataFrame(data=log_dict, index=[0])])
                validation_log_frame.to_csv(
                    str(training_path / 'validation_metrics.csv'), index=False)

            if save_training:
                if save_best and results_dict['average_recall'] > best_avg_recall:
                    best_avg_recall = results_dict['average_recall']
                   
                    save_model('tuned_clip_best', epoch,
                                clip_model, training_path,kes_fusion_projection, kes)
                elif not save_best:
                   
                    save_model(f'tuned_clip_{epoch}', epoch,
                               clip_model, training_path,kes_fusion_projection, kes)


def clip_finetune_cirr(num_epochs: int, clip_model_name: str, learning_rate: float, batch_size: int,
                       validation_frequency: int, transform: str, save_training: bool, encoder: str, save_best: bool,
                       **kwargs):
    """
    Fine-tune CLIP on the CIRR dataset using as combining function the image-text element-wise sum
    :param num_epochs: number of epochs
    :param clip_model_name: CLIP model you want to use: "RN50", "RN101", "RN50x4"...
    :param learning_rate: fine-tuning learning rate
    :param batch_size: batch size
    :param validation_frequency: validation frequency expressed in epoch
    :param transform: preprocess transform you want to use. Should be in ['clip', 'squarepad', 'targetpad']. When
                targetpad is also required to provide `target_ratio` kwarg.
    :param save_training: when True save the weights of the Combiner network
    :param encoder: which CLIP encoder to fine-tune, should be in ['both', 'text', 'image']
    :param save_best: when True save only the weights of the best Combiner wrt three different averages of the metrics
    :param kwargs: if you use the `targetpad` transform you should prove `target_ratio`    :return:
    """

    training_start = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    training_path: Path = Path(
        base_path / f"models/clip_finetuned_on_cirr_{clip_model_name}_{training_start}")
    training_path.mkdir(exist_ok=False, parents=True)

    # Save all the hyperparameters on a file
    with open(training_path / "training_hyperparameters.json", 'w+') as file:
        json.dump(training_hyper_params, file, sort_keys=True, indent=4)

    clip_model, clip_preprocess = clip.load(
        clip_model_name, device=device, jit=False)
    
    # Ensure float32 before initializing KES
    clip_model.float().eval()

    # Stage-1 fusion projection
    kes_fusion_projection = nn.Linear(
        768 + clip_model.visual.output_dim,
        clip_model.visual.output_dim
    ).to(device)

    # KES external assets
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

    cc3m_database = torch.load(
        cc3m_database_path,
        map_location="cpu",
        weights_only=False
    )

    kes = KES(
        clip_model=clip_model,
        faiss_index_path=cc3m_faiss_index_path,
        database=cc3m_database,
        device=device,
        pic2word_checkpoint_path=pic2word_checkpoint_path,
        crossformer_checkpoint_path=crossformer_checkpoint_path
    )


    if encoder == 'text':
        print('Only the CLIP text encoder will be fine-tuned')
        for param in clip_model.visual.parameters():
            param.requires_grad = False
    elif encoder == 'image':
        print('Only the CLIP image encoder will be fine-tuned')
        for param in clip_model.parameters():
            param.requires_grad = False
        for param in clip_model.visual.parameters():
            param.requires_grad = True
    elif encoder == 'both':
        print('Both CLIP encoders will be fine-tuned')
    else:
        raise ValueError(
            "encoder parameter should be in ['text', 'image', both']")

    clip_model.eval().float()
    input_dim = clip_model.visual.input_resolution

    if transform == "clip":
        preprocess = clip_preprocess
        print('CLIP default preprocess pipeline is used')
    elif transform == "squarepad":
        preprocess = squarepad_transform(input_dim)
        print('Square pad preprocess pipeline is used')
    elif transform == "targetpad":
        target_ratio = kwargs['target_ratio']
        preprocess = targetpad_transform(target_ratio, input_dim)
        print(f'Target pad with {target_ratio = } preprocess pipeline is used')
    else:
        raise ValueError(
            "Preprocess transform should be in ['clip', 'squarepad', 'targetpad']")

    # Define the validation datasets
    relative_val_dataset = CIRRDataset('val', 'relative', preprocess)
    classic_val_dataset = CIRRDataset('val', 'classic', preprocess)

    # When fine-tuning only the text encoder we can precompute the index features since they do not change over
    # the epochs
    if encoder == 'text':
        val_index_features, val_index_names = extract_index_features(
            classic_val_dataset, clip_model)

    # Define the train dataset and the combining function
    relative_train_dataset = CIRRDataset('train', 'relative', preprocess)
    relative_train_loader = DataLoader(dataset=relative_train_dataset, batch_size=batch_size,
                                       num_workers=multiprocessing.cpu_count(), pin_memory=False, collate_fn=collate_fn,
                                       drop_last=True, shuffle=True)
    combining_function = element_wise_sum

    # Define the optimizer, the loss and the grad scaler

    optimizer = optim.AdamW([
        {
            'params': filter(
                lambda p: p.requires_grad,
                clip_model.parameters()
            ),
            'lr': learning_rate,
            'betas': (0.9, 0.999),
            'eps': 1e-7
        },
        {
            'params': kes_fusion_projection.parameters(),
            'lr': learning_rate,
            'betas': (0.9, 0.999),
            'eps': 1e-7
        },
        {
            'params': kes.retrieval_fuse.parameters(),
            'lr': learning_rate,
            'betas': (0.9, 0.999),
            'eps': 1e-7
        },
        {
            'params': kes.text_condition.parameters(),
            'lr': learning_rate,
            'betas': (0.9, 0.999),
            'eps': 1e-7
        },
        {
            'params': kes.kes_projection.parameters(),
            'lr': learning_rate,
            'betas': (0.9, 0.999),
            'eps': 1e-7
        }
    ])

    crossentropy_criterion = nn.CrossEntropyLoss()
    # scaler = torch.cuda.amp.GradScaler()
    scaler = torch.amp.GradScaler("cuda")
    # When save_best == True initialize the best results to zero
    if save_best:
        best_harmonic = 0
        best_geometric = 0
        best_arithmetic = 0

    # Define dataframes for CSV logging
    training_log_frame = pd.DataFrame()
    validation_log_frame = pd.DataFrame()

    for epoch in range(num_epochs):
        with experiment.train():
            train_running_results = {
                'images_in_epoch': 0, 'accumulated_train_loss': 0}
            train_bar = tqdm(relative_train_loader, ncols=150)            
            for idx, (reference_images, target_images, captions,reference_names) in enumerate(train_bar):
                images_in_batch = reference_images.size(0)
                step = len(train_bar) * epoch + idx

                optimizer.zero_grad()

                reference_images = reference_images.to(
                    device, non_blocking=True)
                target_images = target_images.to(device, non_blocking=True)
                # Resolve CIRR reference image paths
                reference_image_paths = [
                    base_path
                    / "cirr_dataset"
                    / relative_train_dataset.name_to_relpath[name]
                    for name in reference_names
                ]

                # Generate KES representation
                enriched_captions = kes(
                    reference_images,
                    reference_names,
                    reference_image_paths=reference_image_paths
                )
               
                
                # Extract CLIP and KES features, compute logits and loss
                with torch.amp.autocast("cuda"):
                    reference_features = clip_model.encode_image(
                        reference_images
                    )

                    text_inputs = clip.tokenize(
                        captions,
                        context_length=77,
                        truncate=True
                    ).to(device, non_blocking=True)
                    # Equation (4): Tq = O (+) Rc for the CIRR dataset
                    # O: KES knowledge-enhanced representation (enriched_captions).
                    # Rc: CLIP-encoded relative caption (caption_features).
                    # The fusion operator (+) is implemented as feature concatenation
                    # followed by a learnable projection into the CLIP feature space.
                    caption_features = clip_model.encode_text(
                        text_inputs
                    )

                    # Fuse KES representation with original CLIP text
                    enriched_text_features = kes_fusion_projection(
                        torch.cat(
                            [enriched_captions, caption_features],
                            dim=-1
                        )
                    )

                    # Compose reference image with enriched text
                    # Equation (5): theta_q = Ei(Iq) + Et(Tq)
                    # Ei(Iq): reference_features from the CLIP image encoder.
                    # Et(Tq): enriched_text_features obtained through Equation (4).
                    # The combining_function is assigned to element_wise_sum.
                    # predicted_features represents the composed query embedding.
                    predicted_features = combining_function(
                        reference_features,
                        enriched_text_features
                    )

                    
                    # Equation (6): Stage-1 Batch-wise Contrastive Learning Loss
                    # CIRR Dataset
                    
                    # predicted_features: Composed query embeddings (theta_q^i)
                    # generated through Equation (5).
                    
                    # target_features: Normalized CLIP target-image embeddings
                    # (theta_t^j) for the current training batch.
                    
                    # logits: Computes the scaled pairwise similarity matrix
                    # between composed queries and target-image embeddings.
                    # Scaling factor 100 corresponds to tau = 0.01.
                    
                    # ground_truth: Defines positive query-target pairs using
                    # matching diagonal indices within the batch.
                    
                    # crossentropy_criterion: Calculates the batch-wise
                    # cross-entropy contrastive loss.
                    
                    target_features = F.normalize(# Equation (6)
                        clip_model.encode_image(target_images),
                        dim=-1
                    )

                    logits = (
                        100 * predicted_features @ target_features.T
                    )

                    ground_truth = torch.arange(
                        images_in_batch,
                        dtype=torch.long,
                        device=device
                    )

                    loss = crossentropy_criterion(
                        logits,
                        ground_truth
                    )


                # Backpropagate and update the weights
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                experiment.log_metric(
                    'step_loss', loss.detach().cpu().item(), step=step)
                update_train_running_results(
                    train_running_results, loss, images_in_batch)
                set_train_bar_description(
                    train_bar, epoch, num_epochs, train_running_results)

            train_epoch_loss = float(
                train_running_results['accumulated_train_loss'] / train_running_results['images_in_epoch'])
            experiment.log_metric('epoch_loss', train_epoch_loss, epoch=epoch)

            # Training CSV logging
            training_log_frame = pd.concat(
                [training_log_frame,
                 pd.DataFrame(data={'epoch': epoch, 'train_epoch_loss': train_epoch_loss}, index=[0])])
            training_log_frame.to_csv(
                str(training_path / 'train_metrics.csv'), index=False)

        if epoch % validation_frequency == 0:
            with experiment.validate():
                if encoder != 'text':
                    val_index_features, val_index_names = extract_index_features(
                        classic_val_dataset, clip_model)
                results = compute_cirr_val_metrics(
                             relative_val_dataset,
                            clip_model,
                            val_index_features,
                            val_index_names,
                            combining_function,
                            kes,
                            kes_fusion_projection,
                            preprocess
                )
                group_recall_at1, group_recall_at2, group_recall_at3, recall_at1, recall_at5, recall_at10, recall_at50 = results

                results_dict = {
                    'group_recall_at1': group_recall_at1,
                    'group_recall_at2': group_recall_at2,
                    'group_recall_at3': group_recall_at3,
                    'recall_at1': recall_at1,
                    'recall_at5': recall_at5,
                    'recall_at10': recall_at10,
                    'recall_at50': recall_at50,
                    'mean(R@5+R_s@1)': (group_recall_at1 + recall_at5) / 2,
                    'arithmetic_mean': mean(results),
                    'harmonic_mean': harmonic_mean(results),
                    'geometric_mean': geometric_mean(results)
                }
                print(json.dumps(results_dict, indent=4))

                experiment.log_metrics(
                    results_dict,
                    epoch=epoch
                )

                # Validation CSV logging
                log_dict = {'epoch': epoch}
                log_dict.update(results_dict)
                validation_log_frame = pd.concat(
                    [validation_log_frame, pd.DataFrame(data=log_dict, index=[0])])
                validation_log_frame.to_csv(
                    str(training_path / 'validation_metrics.csv'), index=False)

                if save_training:
                    if save_best and results_dict['arithmetic_mean'] > best_arithmetic:
                        best_arithmetic = results_dict['arithmetic_mean']

                        save_model(
                                    'tuned_clip_arithmetic',
                                    epoch,
                                    clip_model,
                                    training_path,
                                    kes_fusion_projection,
                                    kes
                        )
                    if save_best and results_dict['harmonic_mean'] > best_harmonic:
                        best_harmonic = results_dict['harmonic_mean']

                        save_model(
                                    'tuned_clip_harmonic',
                                    epoch,
                                    clip_model,
                                    training_path,
                                    kes_fusion_projection,
                                    kes
                        )
                    if save_best and results_dict['geometric_mean'] > best_geometric:
                        best_geometric = results_dict['geometric_mean']

                        save_model(
                            'tuned_clip_geometric',
                            epoch,
                            clip_model,
                            training_path,
                            kes_fusion_projection,
                            kes
                        )
                    if not save_best:

                        save_model(
                            f'tuned_clip_{epoch}',
                            epoch,
                            clip_model,
                            training_path,
                            kes_fusion_projection,
                            kes
                        )




def clip_finetune_fashion200k(
    num_epochs: int,
    clip_model_name: str,
    learning_rate: float,
    batch_size: int,
    validation_frequency: int,
    transform: str,
    save_training: bool,
    encoder: str,
    save_best: bool,
    **kwargs
):
    """
    ConFus-Net Stage-1 training on Fashion200K.

    CLIP image/text encoders + KES + fusion projection.
    Fashion200K validation will be added in F200K-3.
    """

    if batch_size < 2:
        raise ValueError(
            "Batch size must be at least 2 for contrastive training."
        )

    if validation_frequency < 1:
        raise ValueError(
            "validation_frequency must be at least 1."
        )

    # Track best Fashion200K retrieval performance.
    best_validation_score = float("-inf")
    best_validation_epoch = -1

    
    # 1. Create training directory
    
    training_start = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    training_path = (
        base_path
        / "models"
        / f"clip_finetuned_on_fashion200k_"
          f"{clip_model_name}_{training_start}"
    )

    training_path.mkdir(
        exist_ok=False,
        parents=True
    )

    with open(
        training_path / "training_hyperparameters.json",
        "w"
    ) as file:
        json.dump(
            training_hyper_params,
            file,
            sort_keys=True,
            indent=4
        )

    
    # 2. Initialize CLIP
    
    clip_model, clip_preprocess = clip.load(
        clip_model_name,
        device=device,
        jit=False
    )

    clip_model.float().eval()

    feature_dim = clip_model.visual.output_dim

    kes_fusion_projection = nn.Linear(
        768 + feature_dim,
        feature_dim
    ).to(device)

    
    # 3. Initialize KES
    
    cc3m_faiss_index_path = (
        "/home/ikhlaq/CIR_Project/CC3M/"
        "cc3m_500000.index"
    )

    cc3m_database_path = (
        "/home/ikhlaq/CIR_Project/CC3M/"
        "cc3m_500000_database.pt"
    )

    pic2word_checkpoint_path = (
        "/home/ikhlaq/CIR_Project/Pic2Word/"
        "pic2word_model.pt"
    )

    crossformer_checkpoint_path = (
        "/home/ikhlaq/CIR_Project/KEDS/"
        "crossformer_checkpoint.pt"
    )

    cc3m_database = torch.load(
        cc3m_database_path,
        map_location="cpu",
        weights_only=False
    )

    kes = KES(
        clip_model=clip_model,
        faiss_index_path=cc3m_faiss_index_path,
        database=cc3m_database,
        device=device,
        pic2word_checkpoint_path=pic2word_checkpoint_path,
        crossformer_checkpoint_path=crossformer_checkpoint_path
    )

    # 4. Configure CLIP encoder training
    
    if encoder == "text":
        for param in clip_model.visual.parameters():
            param.requires_grad = False

    elif encoder == "image":
        for param in clip_model.parameters():
            param.requires_grad = False

        for param in clip_model.visual.parameters():
            param.requires_grad = True

    elif encoder != "both":
        raise ValueError(
            "encoder must be 'text', 'image', or 'both'"
        )

    clip_model.float()

    
    # 5. Image preprocessing
    
    input_dim = clip_model.visual.input_resolution

    if transform == "clip":
        preprocess = clip_preprocess

    elif transform == "squarepad":
        preprocess = squarepad_transform(input_dim)

    elif transform == "targetpad":
        preprocess = targetpad_transform(
            kwargs["target_ratio"],
            input_dim
        )

    else:
        raise ValueError(
            "transform must be clip, squarepad or targetpad"
        )

    
    # 6. Fashion200K training dataset
    
    relative_train_dataset = Fashion200KDataset(
        split="train",
        mode="relative",
        preprocess=preprocess
    )

    # Fashion200K validation datasets.
    # The retrieval evaluator initializes the test query
    # and gallery datasets internally.

    print("Fashion200K Stage-1 datasets configured.")
    print("Training samples:", len(relative_train_dataset))

    relative_train_loader = DataLoader(
        dataset=relative_train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=True
    )

    if len(relative_train_loader) == 0:
        raise ValueError(
            "Not enough training samples for batch size."
        )

    combining_function = element_wise_sum

    
    # 7. Optimizer
    
    optimizer = optim.AdamW(
        [
            {
                "params": filter(
                    lambda p: p.requires_grad,
                    clip_model.parameters()
                ),
                "lr": learning_rate
            },
            {
                "params": kes_fusion_projection.parameters(),
                "lr": learning_rate
            },
            {
                "params": kes.retrieval_fuse.parameters(),
                "lr": learning_rate
            },
            {
                "params": kes.text_condition.parameters(),
                "lr": learning_rate
            },
            {
                "params": kes.kes_projection.parameters(),
                "lr": learning_rate
            }
        ],
        betas=(0.9, 0.999),
        eps=1e-7
    )

    crossentropy_criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    training_log_frame = pd.DataFrame()

    
    # 8. Fashion200K training loop
    
    for epoch in range(num_epochs):

        clip_model.train()
        kes_fusion_projection.train()
        kes.retrieval_fuse.train()
        kes.text_condition.train()
        kes.kes_projection.train()

        # Frozen CLIP encoders must remain in eval mode
        if encoder == "text":
            clip_model.visual.eval()
        elif encoder == "image":
            clip_model.transformer.eval()

        train_running_results = {
            "images_in_epoch": 0,
            "accumulated_train_loss": 0
        }

        train_bar = tqdm(
            relative_train_loader,
            ncols=150,
            desc=f"Fashion200K Epoch {epoch + 1}"
        )

        for idx, (
            reference_images,
            target_images,
            captions,
            reference_names
        ) in enumerate(train_bar):

            images_in_batch = reference_images.size(0)

            optimizer.zero_grad(set_to_none=True)

            reference_images = reference_images.to(
                device,
                non_blocking=True
            )

            target_images = target_images.to(
                device,
                non_blocking=True
            )

            # Resolve Fashion200K reference image paths
            reference_image_paths = [
                relative_train_dataset.dataset_path / name
                for name in reference_names
            ]

            # KES knowledge enrichment
            enriched_captions = kes(
                reference_images,
                reference_names,
                reference_image_paths=reference_image_paths
            )

            # CLIP encoding and knowledge fusion
            with torch.amp.autocast("cuda"):

                reference_features = (
                    clip_model.encode_image(reference_images)
                )

                text_inputs = clip.tokenize(
                    list(captions),
                    context_length=77,
                    truncate=True
                ).to(device)
                # Equation (4): Tq = O (+) Rc for the Fashion200K
                # O: KES knowledge-enhanced representation (enriched_captions).
                # Rc: CLIP-encoded relative caption (caption_features).
                # The fusion operator (+) is implemented as feature concatenation
                # followed by a learnable projection into the CLIP feature space.
                caption_features = (
                    clip_model.encode_text(text_inputs)
                )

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
                # Equation (5): theta_q = Ei(Iq) + Et(Tq)
                # Ei(Iq): reference_features from the CLIP image encoder.
                # Et(Tq): enriched_text_features obtained through Equation (4).
                # The combining_function is assigned to element_wise_sum.
                # predicted_features represents the composed query embedding.
                predicted_features = combining_function(
                    reference_features,
                    enriched_text_features
                )

                # Equation (6): Stage-1 Batch-wise Contrastive Learning Loss
                # Fashion200K Dataset
               
                # predicted_features: Composed query embeddings (theta_q^i)
                # generated through Equation (5).
               
                # The composed query embeddings are explicitly L2-normalized
                # before calculating query-target similarity scores.
               
                # target_features: L2-normalized CLIP target-image embeddings
                # (theta_t^j) for the current training batch.
               
                # logits: Computes the scaled query-target similarity matrix
                # using matrix multiplication and a fixed scaling factor
                # of 100 (temperature tau = 0.01).
               
                # ground_truth: Identifies positive query-target pairs
                # through diagonal indices in the similarity matrix.
               
                # crossentropy_criterion: Calculates the batch-wise
                # cross-entropy contrastive learning loss.
                predicted_features = F.normalize(
                    predicted_features,
                    dim=-1
                )

                target_features = F.normalize(
                    clip_model.encode_image(target_images),
                    dim=-1
                )

                logits = (
                    100 * predicted_features @ target_features.T
                )

                ground_truth = torch.arange(
                    images_in_batch,
                    dtype=torch.long,
                    device=device
                )

                loss = crossentropy_criterion(
                    logits,
                    ground_truth
                )

            # Backpropagation
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            update_train_running_results(
                train_running_results,
                loss,
                images_in_batch
            )

            set_train_bar_description(
                train_bar,
                epoch,
                num_epochs,
                train_running_results
            )

        
        # 9. Epoch logging
        
        train_epoch_loss = (
            train_running_results["accumulated_train_loss"]
            / train_running_results["images_in_epoch"]
        )

        print(
            f"Fashion200K Epoch {epoch + 1}/{num_epochs}"
            f" | Loss: {train_epoch_loss:.6f}"
        )

        training_log_frame = pd.concat(
            [
                training_log_frame,
                pd.DataFrame([{
                    "epoch": epoch + 1,
                    "train_epoch_loss": train_epoch_loss
                }])
            ],
            ignore_index=True
        )

        training_log_frame.to_csv(
            training_path / "train_metrics.csv",
            index=False
        )

        
        
        # 10. Fashion200K validation
        
        should_validate = (
            (epoch + 1) % validation_frequency == 0
            or epoch + 1 == num_epochs
        )

        if should_validate:

            print(
                f"\nRunning Fashion200K validation "
                f"after epoch {epoch + 1}..."
            )

            clip_model.eval()
            kes.eval()
            kes_fusion_projection.eval()

            validation_metrics = fashion200k_val_retrieval(
                combining_function=combining_function,
                clip_model=clip_model,
                preprocess=preprocess,
                kes=kes,
                kes_fusion_projection=kes_fusion_projection,
                batch_size=min(batch_size, 4),
                query_chunk_size=32
            )

            recall_at1 = validation_metrics["recall_at1"]
            recall_at5 = validation_metrics["recall_at5"]
            recall_at10 = validation_metrics["recall_at10"]
            recall_at50 = validation_metrics["recall_at50"]
            recall_at100 = validation_metrics["recall_at100"]

            # Mean Recall@10 and Recall@50 determines
            # the best Fashion200K Stage-1 checkpoint.
            validation_score = (
                recall_at10 + recall_at50
            ) / 2.0

            print("\nFashion200K Validation Summary")
            print("--------------------------------")
            print(f"Epoch:      {epoch + 1}")
            print(f"Recall@1:   {recall_at1:.2f}%")
            print(f"Recall@5:   {recall_at5:.2f}%")
            print(f"Recall@10:  {recall_at10:.2f}%")
            print(f"Recall@50:  {recall_at50:.2f}%")
            print(f"Recall@100: {recall_at100:.2f}%")
            print(f"Score:      {validation_score:.2f}")

            # Append validation results to the log.
            validation_log = {
                "epoch": epoch + 1,
                "train_epoch_loss": train_epoch_loss,
                "recall_at1": recall_at1,
                "recall_at5": recall_at5,
                "recall_at10": recall_at10,
                "recall_at50": recall_at50,
                "recall_at100": recall_at100,
                "validation_score": validation_score
            }

            validation_log_path = (
                training_path / "validation_metrics.csv"
            )

            validation_log_frame = pd.DataFrame(
                [validation_log]
            )

            validation_log_frame.to_csv(
                validation_log_path,
                mode="a",
                header=not validation_log_path.exists(),
                index=False
            )

            # 11. Save best Fashion200K checkpoint
            
            if validation_score > best_validation_score:

                best_validation_score = validation_score
                best_validation_epoch = epoch + 1

                print(
                    f"New best Fashion200K score: "
                    f"{best_validation_score:.2f}"
                )

                if save_best:

                    save_model(
                        "tuned_clip_best",
                        epoch,
                        clip_model,
                        training_path,
                        kes_fusion_projection,
                        kes
                    )

                    print(
                        "Best Fashion200K Stage-1 "
                        "checkpoint saved."
                    )

        
        # 12. Save per-epoch checkpoint
        
        if save_training:

            save_model(
                f"tuned_clip_epoch_{epoch + 1}",
                epoch,
                clip_model,
                training_path,
                kes_fusion_projection,
                kes
            )

    
    # 13. Training completed
    
    print("\nFashion200K Stage-1 training completed.")
    print(
        f"Best validation epoch: "
        f"{best_validation_epoch}"
    )
    print(
        f"Best validation score: "
        f"{best_validation_score:.2f}"
    )
    print(
        f"Model directory: {training_path}"
    )


    print("Fashion200K Stage-1 training completed.")




if __name__ == '__main__':
    # ArgumentParser() is a class from Python's built-in argparse module

    parser = ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        help="should be either 'CIRR' or 'fashionIQ'")
    # the api-key through comet should be generated 
    parser.add_argument("--api-key", type=str, help="api for Comet logging",
                        default="**********")
    parser.add_argument("--workspace", type=str,
                        help="workspace of Comet logging", default="akhlaq-ahmed")
    parser.add_argument("--experiment-name", type=str,
                        help="name of the experiment on Comet", default="Confus-Net-FashionIQ-Tuning")
    parser.add_argument("--num-epochs", default=300,
                        type=int, help="number training epochs")
    parser.add_argument("--seed", default=42,
                    type=int, help="Random seed for Stage-1 training")
    parser.add_argument("--clip-model-name", default="RN50x4",
                        type=str, help="CLIP model to use, e.g 'RN50', 'RN50x4'")
    parser.add_argument("--encoder", default='both', type=str,
                        help="Which CLIP encoder to fine-tune, should be in ['both', 'text', 'image']")
    parser.add_argument("--learning-rate", default=2e-6,
                        type=float, help="Learning rate")
    parser.add_argument("--batch-size", default=512,
                        type=int, help="Batch size")
    parser.add_argument("--validation-frequency", default=1,
                        type=int, help="Validation frequency expressed in epochs")

    # This argument controls how aggressively the TargetPad preprocessing pads images to make them square.
    # --target-ratio sets the aspect ratio threshold for padding. Only images with an aspect ratio greater than this value will be padded. The default is 1.25.
    parser.add_argument("--target-ratio", default=1.25,
                        type=float, help="TargetPad target ratio")
    parser.add_argument("--transform", default="targetpad", type=str,
                        help="Preprocess pipeline, should be in ['clip', 'squarepad', 'targetpad'] ")

    # These two flags control HOW and WHAT model checkpoints are saved during training.
    parser.add_argument("--save-training", dest="save_training", action='store_true',
                        help="Whether save the training model")
    parser.add_argument("--save-best", dest="save_best", action='store_true',
                        help="Save only the best model during training")

    args = parser.parse_args()
   
    if args.dataset.lower() not in ['fashioniq', 'cirr', 'fashion200k']:
        raise ValueError(
            "Dataset should be 'CIRR', 'FashionIQ', or 'Fashion200K'"
        )

# list of hyperparameters i.e; parameters which control the training loop
# or which are handle/set by the AI engineer
    set_random_seed(args.seed)
    training_hyper_params = {
         "seed": args.seed,
        "num_epochs": args.num_epochs,
        "clip_model_name": args.clip_model_name,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "validation_frequency": args.validation_frequency,
        "transform": args.transform,
        "target_ratio": args.target_ratio,
        "save_training": args.save_training,
        "encoder": args.encoder,
        "save_best": args.save_best
    }

    # workspace setting at comet_ml
    # Experiment is a class defined in the comet_ml library.
    # experiment object is declared with the a call to constructor
    if args.api_key and args.workspace:
        print("Comet logging ENABLED")

        experiment = Experiment(
            api_key=args.api_key,
            # project_name=f"{args.dataset} clip fine-tuning",
            project_name=f"{args.dataset} Confus-Net-FashionIQ-Fine-Tuning",
            workspace=args.workspace,
            disabled=False
        )
        if args.experiment_name:
            experiment.set_name(args.experiment_name)
    else:
        print("Comet loging DISABLED, in order to enable it you need to provide an api key and a workspace")
        experiment = Experiment(
            api_key="",
            project_name="",
            workspace="",
            disabled=True
        )
    experiment.log_code(folder=str(base_path / 'Confus_Net_Code'))
    experiment.log_parameters(training_hyper_params)
    # experiment.log_other("git_tracking", "disabled")
    # workspace setting at comet_ml ends here

    if args.dataset.lower() == 'cirr':
        clip_finetune_cirr(**training_hyper_params)
    elif args.dataset.lower() == 'fashioniq':
        # The ** operator is called "dictionary unpacking".
        training_hyper_params.update({'train_dress_types': [
                                     'dress', 'toptee', 'shirt'], 'val_dress_types': ['dress', 'toptee', 'shirt']})
        clip_finetune_fiq(**training_hyper_params)
    elif args.dataset.lower() == "fashion200k":
        clip_finetune_fashion200k(**training_hyper_params)
