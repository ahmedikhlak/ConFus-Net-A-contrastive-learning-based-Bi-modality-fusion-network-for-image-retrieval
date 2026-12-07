import torch
from torch import nn
import torch.nn.functional as F


class Combiner(nn.Module):
    """
    Combiner module which once trained fuses textual and visual information
    """

    def __init__(self, clip_feature_dim: int, projection_dim: int, hidden_dim: int):
        """
        :param clip_feature_dim: CLIP input feature dimension
        :param projection_dim: projection dimension
        :param hidden_dim: hidden dimension
        """
        super(Combiner, self).__init__()
        self.text_projection_layer = nn.Linear(
            clip_feature_dim, projection_dim)
        self.image_projection_layer = nn.Linear(
            clip_feature_dim, projection_dim)

        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.2)

        self.combiner_layer = nn.Linear(projection_dim * 2, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, clip_feature_dim)

        self.dropout3 = nn.Dropout(0.2)
        self.dynamic_scalar = nn.Sequential(nn.Linear(projection_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(0.2),
                                            nn.Linear(hidden_dim, 1), nn.Sigmoid())

        self.logit_scale = 100

    def forward(self, image_features: torch.tensor, text_features: torch.tensor,
                target_features: torch.tensor) -> torch.tensor:
        """
        Takes as input a triplet: image_features, text_features and target_features and outputs the logits which are
        the normalized dot product between the predicted features and the target_features.
        The logits are also multiplied by logit_scale parameter
        :param image_features: CLIP reference image features
        :param text_features: CLIP relative caption features
        :param target_features: CLIP target image features
        :return: scaled logits
        """
        predicted_features = self.combine_features(
            image_features, text_features)
        target_features = F.normalize(target_features, dim=-1)

        logits = self.logit_scale * predicted_features @ target_features.T
        return logits
    
    # Equation (7): Residual Image-Text Composition
    # theta_q_tilde = R_theta(Ei_tilde(Iq), Et_tilde(Tq))
    
    # image_features: Stage-1 fine-tuned CLIP image embeddings.
    # text_features: Stage-1 fine-tuned CLIP text embeddings.
    
    # The RN performs:
    # 1. Independent image and text feature projections.
    # 2. Concatenation and nonlinear feature fusion.
    # 3. Dynamic scalar estimation for residual weighting.
    # 4. Residual combination of image, text, and fused features.
    # 5. L2 normalization of the final query representation.
    
    # The normalized output represents theta_q_tilde.
    
    # Shared by FashionIQ, CIRR, and Fashion200K.
    
    def combine_features(self, image_features: torch.tensor, text_features: torch.tensor) -> torch.tensor:
        """
        Combine the reference image features and the caption features. It outputs the predicted features
        :param image_features: CLIP reference image features
        :param text_features: CLIP relative caption features
        :return: predicted features
        """
        text_projected_features = self.dropout1(
            F.relu(self.text_projection_layer(text_features)))
        image_projected_features = self.dropout2(
            F.relu(self.image_projection_layer(image_features)))

        raw_combined_features = torch.cat(
            (text_projected_features, image_projected_features), -1)
        combined_features = self.dropout3(
            F.relu(self.combiner_layer(raw_combined_features)))
        dynamic_scalar = self.dynamic_scalar(raw_combined_features)
        output = self.output_layer(combined_features) + dynamic_scalar * text_features + (
            1 - dynamic_scalar) * image_features
        return F.normalize(output, dim=-1)
