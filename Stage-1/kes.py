import sys
from pathlib import Path
import torch
import torch.nn as nn
from PIL import Image
from einops import rearrange
from retrieval import RetrievalModule
from reranking import ReverseReranker
from pic2word_mapping import load_pic2word_mapping

# CROSS-ATTENTION MODULE
class CrossAttention(nn.Module):
    """
    Multi-head cross-attention.

    Query:     [B, 1, 768]
    Key/Value: [B, 5, 768]
    Output:    [B, 1, 768]
    """
    def __init__(
        self,
        q_dim=768,
        k_dim=768,
        v_dim=768,
        heads=8,
        dim_head=64,
        dropout=0.0
    ):
        super().__init__()

        inner_dim = heads * dim_head

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_q = nn.Linear(q_dim, inner_dim, bias=True)
        self.to_k = nn.Linear(k_dim, inner_dim, bias=True)
        self.to_v = nn.Linear(v_dim, inner_dim, bias=True)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, q_dim),
            nn.Dropout(dropout)
        )

    def forward(self, q, k, v):

        q = rearrange(
            self.to_q(q),
            "b n (h d) -> b h n d",
            h=self.heads
        )

        k = rearrange(
            self.to_k(k),
            "b n (h d) -> b h n d",
            h=self.heads
        )

        v = rearrange(
            self.to_v(v),
            "b n (h d) -> b h n d",
            h=self.heads
        )

        scores = torch.einsum(
            "b h i d, b h j d -> b h i j",
            q, k
        ) * self.scale

        weights = scores.softmax(dim=-1)

        output = torch.einsum(
            "b h i j, b h j d -> b h i d",
            weights, v
        )

        output = rearrange(
            output,
            "b h n d -> b n (h d)"
        )

        return self.to_out(output)

# CROSSFORMER MODULE
class CrossFormer(nn.Module):
    """
    Stack of cross-attention layers.
    """
    def __init__(
        self,
        q_dim=768,
        k_dim=768,
        v_dim=768,
        num_layers=3,
        heads=8,
        dim_head=64,
        dropout=0.0
    ):
        super().__init__()

        self.cross_layers = nn.ModuleList([
            CrossAttention(
                q_dim=q_dim,
                k_dim=k_dim,
                v_dim=v_dim,
                heads=heads,
                dim_head=dim_head,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, q, k, v):

        for layer in self.cross_layers:
            q = layer(q, k, v)

        return q

# KNOWLEDGE EMBEDDED STREAM (KES)
class KES(nn.Module):

    def __init__(
        self,
        clip_model,
        faiss_index_path,
        database,
        device,
        pic2word_checkpoint_path=None,
        crossformer_checkpoint_path=None
    ):
        super().__init__()

        self.clip_model = clip_model
        self.device = device

        # PROJECT PATH CONFIGURATION
        
        self.project_root = Path(
            "/home/ikhlaq/CIR_Project"
        )

        # CC3M image directory

        self.cc3m_image_root = (
            self.project_root / "CC3M" / "images"
        )

        # FashionIQ image directory

        self.fashioniq_image_root = (
            Path(__file__).absolute().parents[1]
            / "fashionIQ_dataset"
            / "images_png"
        )

        # PIC2WORD CHECKPOINT PATH
        
        if pic2word_checkpoint_path is None:
            pic2word_checkpoint_path = (
                self.project_root
                / "Pic2Word"
                / "pic2word_model.pt"
            )

        self.pic2word_checkpoint_path = Path(
            pic2word_checkpoint_path
        )
        
        # CROSSFORMER CHECKPOINT PATH
        
        if crossformer_checkpoint_path is None:
            crossformer_checkpoint_path = (
                self.project_root
                / "CrossFormer"
                / "crossformer_model.pt"
            )

        self.crossformer_checkpoint_path = Path(
            crossformer_checkpoint_path
        )
        
        # PIC2WORD IMAGE ENCODING BATCH SIZE
        
        self.pic2word_image_batch_size = 32

        
        # FAISS RETRIEVAL
        
        self.retrieval = RetrievalModule(
            faiss_index_path=faiss_index_path,
            database=database
        )

        
        # REVERSE RE-RANKING
        
        self.reranker = ReverseReranker(
            retrieval_top_k=15,
            final_top_k=5
        )
        
        # PRETRAINED PIC2WORD MODEL
        
        self.pic2word_model = self._load_pic2word_clip(
            self.pic2word_checkpoint_path
        )

        self.mapping_network = load_pic2word_mapping(
            self.pic2word_checkpoint_path,
            device=self.device
        )

        self.pic2word_tokenize = (
            self._load_pic2word_tokenizer()
        )

        self.pic2word_model.eval()
        self.mapping_network.eval()

        # Keep pretrained Pic2Word components frozen.

        for param in self.pic2word_model.parameters():
            param.requires_grad = False

        for param in self.mapping_network.parameters():
            param.requires_grad = False
        
        # VISUAL CROSSFORMER
        
        # Query: Concept-1
        # Key/Value: Concepts 7-11

        self.retrieval_fuse = CrossFormer(
            q_dim=768,
            k_dim=768,
            v_dim=768,
            num_layers=3
        ).to(self.device)

        # TEXT CROSSFORMER
        # Query: Concept-1
        # Key/Value: Concepts 2-6

        self.text_condition = CrossFormer(
            q_dim=768,
            k_dim=768,
            v_dim=768,
            num_layers=3
        ).to(self.device)

        # Project concatenated KES features to 768 dimensions
        self.kes_projection = nn.Linear(
           in_features=2304,
           out_features=768
        ).to(self.device)
        
        # LOAD PRETRAINED CROSSFORMER WEIGHTS
       
        self._load_crossformer_checkpoint(
            self.crossformer_checkpoint_path
        )

    # CROSSFORMER CHECKPOINT LOADER
    def _load_crossformer_checkpoint(self, checkpoint_path):
        """
        Load both CrossFormer branches from a checkpoint.

        Supported formats:

        1. {
             "retrieval_fuse": state_dict,
             "text_condition": state_dict
           }

        2. A combined state_dict containing keys prefixed
           with retrieval_fuse. and text_condition.

        Weights must match the implemented architecture.
        """

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                "CrossFormer pretrained checkpoint not found: "
                f"{checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        if not isinstance(checkpoint, dict):
            raise TypeError(
                "CrossFormer checkpoint must be a dictionary."
            )

        if (
            "retrieval_fuse" in checkpoint
            and "text_condition" in checkpoint
        ):

            visual_state = checkpoint["retrieval_fuse"]
            text_state = checkpoint["text_condition"]
        else:

            state = checkpoint.get(
                "state_dict",
                checkpoint
            )

            state = {
                k.removeprefix("module."): v
                for k, v in state.items()
            }

            visual_state = {
                k[len("retrieval_fuse."):]: v
                for k, v in state.items()
                if k.startswith("retrieval_fuse.")
            }

            text_state = {
                k[len("text_condition."):]: v
                for k, v in state.items()
                if k.startswith("text_condition.")
            }

            if not visual_state or not text_state:
                raise KeyError(
                    "Checkpoint does not contain compatible "
                    "weights for both CrossFormer branches."
                )

        self.retrieval_fuse.load_state_dict(
            visual_state,
            strict=True
        )

        self.text_condition.load_state_dict(
            text_state,
            strict=True
        )

        print(
            "CrossFormer pretrained weights loaded from:",
            checkpoint_path
        )

    # PIC2WORD CLIP LOADER
    def _load_pic2word_clip(self, checkpoint_path):

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Pic2Word checkpoint not found: {checkpoint_path}"
            )

        pic2word_root = (
            self.project_root / "Pic2Word"
        )

        if str(pic2word_root) not in sys.path:
            sys.path.insert(
                0,
                str(pic2word_root)
            )

        from model.model import build_model
        from third_party.open_clip.clip import _transform

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        if "state_dict" not in checkpoint:
            raise KeyError(
                "Pic2Word checkpoint missing 'state_dict'."
            )

        state_dict = checkpoint["state_dict"]

        cleaned_state_dict = {
            k.removeprefix("module."): v
            for k, v in state_dict.items()
        }

        model = build_model(
            cleaned_state_dict
        )

        model = model.to(self.device)
        model.eval()

        self.pic2word_preprocess = _transform(
            model.visual.input_resolution,
            is_train=False
        )

        return model

    
    # PIC2WORD TOKENIZER
    def _load_pic2word_tokenizer(self):

        pic2word_root = (
            self.project_root / "Pic2Word"
        )

        if str(pic2word_root) not in sys.path:
            sys.path.insert(
                0,
                str(pic2word_root)
            )

        from third_party.open_clip.clip import tokenize

        return tokenize

    # PIC2WORD IMAGE ENCODER
    def _encode_pic2word_images(self, image_paths):

        preprocessed_images = []

        for image_path in image_paths:

            image_path = Path(image_path)

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )

            with Image.open(image_path) as image:

                image = image.convert("RGB")

                image_tensor = (
                    self.pic2word_preprocess(image)
                )

            preprocessed_images.append(
                image_tensor
            )

        image_batch = torch.stack(
            preprocessed_images,
            dim=0
        )

        encoded_features = []

        with torch.no_grad():

            for start in range(
                0,
                image_batch.size(0),
                self.pic2word_image_batch_size
            ):

                end = min(
                    start + self.pic2word_image_batch_size,
                    image_batch.size(0)
                )

                chunk = image_batch[start:end].to(
                    self.device,
                    non_blocking=True
                )

                features = (
                    self.pic2word_model.encode_image(
                        chunk
                    )
                )

                encoded_features.append(
                    features.cpu()
                )

        return torch.cat(
            encoded_features,
            dim=0
        )

    # GENERATE CONCEPT-1
        
    def _generate_concept_1(
        self,
        reference_names,
        reference_image_paths=None
    ):

        if reference_image_paths is None:
            image_paths = [
                self.fashioniq_image_root / f"{name}.png"
                for name in reference_names
            ]
        else:
            image_paths = [
                Path(path) for path in reference_image_paths
            ]

        if len(image_paths) != len(reference_names):
            raise ValueError(
                "Reference image paths and names must have equal lengths."
            )
        features = self._encode_pic2word_images(
                image_paths
        )

        mapping_dtype = next(
            self.mapping_network.parameters()
        ).dtype

        features = features.to(
            device=self.device,
            dtype=mapping_dtype
        )

        # Equation (3): Mn(Iq) - mapped reference-image concept.
        with torch.no_grad():

            mapped_features = (
                self.mapping_network(features)
            )

        return mapped_features.unsqueeze(1)

    
    # GENERATE CONCEPTS 2-6
    def _generate_concepts_2_to_6(
        self,
        batch_reranked_results
    ):
        batch_size = len(
            batch_reranked_results
        )

        for results in batch_reranked_results:

            if len(results) != 5:
                raise ValueError(
                    "Expected five reranked captions."
                )

        flat_captions = [
            result["caption"]
            for results in batch_reranked_results
            for result in results
        ]

        tokens = self.pic2word_tokenize(
            flat_captions,
            context_length=77
        ).to(self.device)

        # Equation (3): {t_r^k}_{k=1}^{5} -
        # Textual embeddings of the five retrieved captions.
        with torch.no_grad():
            features = (
                self.pic2word_model.encode_text(
                    tokens
                )
            )

        return features.reshape(
            batch_size,
            5,
            -1
        )
    
    # GENERATE CONCEPTS 7-11

    def _generate_concepts_7_to_11(
        self,
        batch_reranked_results
    ):

        batch_size = len(
            batch_reranked_results
        )

        for results in batch_reranked_results:

            if len(results) != 5:
                raise ValueError(
                    "Expected five reranked images."
                )

        image_paths = [
            self.cc3m_image_root
            / result["image_name"]
            for results in batch_reranked_results
            for result in results
        ]

        features = self._encode_pic2word_images(
            image_paths
        )

        mapping_dtype = next(
            self.mapping_network.parameters()
        ).dtype

        features = features.to(
            device=self.device,
            dtype=mapping_dtype
        )

        # Equation (3): Mn({i_r^k}_{k=1}^{5}) -
        # Mapped concepts of the five retrieved images.
        with torch.no_grad():

            mapped_features = (
                self.mapping_network(features)
            )

        return mapped_features.reshape(
            batch_size,
            5,
            -1
        )

    
    # COMPLETE KES FORWARD PASS
    def forward(
          self,
          reference_images,
          reference_names,
          reference_image_paths=None
    ):

        # STEP 1: REFERENCE IMAGE ENCODING
        with torch.no_grad():

            reference_features = (
                self.clip_model.encode_image(
                    reference_images
                )
            )

        # STEP 2: TOP-15 RETRIEVAL + TOP-5 RE-RANKING
        
        batch_reranked_results = []

        for reference_feature in reference_features:

            retrieval_results = (
                self.retrieval.retrieve(
                    reference_feature,
                    top_k=15,
                    return_embeddings=True
                )
            )

            reranked_results = (
                self.reranker.rerank(
                    reference_feature,
                    retrieval_results
                )
            )

            batch_reranked_results.append(
                reranked_results
            )

        # STEP 3: GENERATE 11 CONCEPTS
        
        concept_1 = self._generate_concept_1(
                reference_names,
                reference_image_paths=reference_image_paths
        )

        concepts_2_to_6 = (
            self._generate_concepts_2_to_6(
                batch_reranked_results
            )
        )

        concepts_7_to_11 = (
            self._generate_concepts_7_to_11(
                batch_reranked_results
            )
        )

        # STEP 4: MATCH ATTENTION DTYPE
        
        attention_dtype = next(
            self.retrieval_fuse.parameters()
        ).dtype

        concept_1 = concept_1.to(
            device=self.device,
            dtype=attention_dtype
        )

        concepts_2_to_6 = concepts_2_to_6.to(
            device=self.device,
            dtype=attention_dtype
        )

        concepts_7_to_11 = concepts_7_to_11.to(
            device=self.device,
            dtype=attention_dtype
        )

        # STEP 5: VISUAL CROSS-ATTENTION
        # Equation (3): CA(Mn(Iq), Mn({i_r^k}_{k=1}^{5}))
        # Query: mapped reference image (Concept-1).
        # Key/Value: five mapped retrieved images (Concepts 7-11).
        visual_context = self.retrieval_fuse(
            concept_1,
            concepts_7_to_11,
            concepts_7_to_11
        )

        # STEP 6: TEXT CROSS-ATTENTION
        # ====================================================
        # Equation (3): CA(Mn(Iq), {t_r^k}_{k=1}^{5})
        # Query: mapped reference image (Concept-1).
        # Key/Value: five textual concepts (Concepts 2-6).
        text_context = self.text_condition(
            concept_1,
            concepts_2_to_6,
            concepts_2_to_6
        )

        # STEP 7: FLATTEN FOR STAGE-1 FUSION
        # Equation (3): O = Concat(Mn(Iq), Visual_CA, Text_CA)
        # Concatenate the reference concept and both attention outputs.
        # The concatenation preserves the ordering in Equation (3)
        kes_output = torch.cat(
            [
                concept_1,
                visual_context,
                text_context
            ],
            dim=1
        )

        kes_output = kes_output.flatten(start_dim=1)
        # Project the complete KES representation to 768 dimensions
        kes_output = self.kes_projection(kes_output)

       return kes_output
