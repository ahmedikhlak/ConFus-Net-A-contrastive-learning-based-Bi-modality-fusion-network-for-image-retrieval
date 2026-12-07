import torch
import torch.nn as nn

# Equation (3): Mn denotes the pretrained Pic2Word mapping network.
# It transforms image embeddings into 768-dimensional concept features.
# The same mapping network is applied to the reference image and
# the five retrieved images in the KES module.
class IM2TEXT(nn.Module):
    def __init__(
        self,
        embed_dim=768,
        middle_dim=512,
        output_dim=768,
        n_layer=2
    ):
        super().__init__()

        self.fc_out = nn.Linear(middle_dim, output_dim)

        layers = []
        dim = embed_dim

        for _ in range(n_layer):
            layers.append(
                nn.Sequential(
                    nn.Linear(dim, middle_dim),
                    nn.ReLU()
                )
            )
            dim = middle_dim

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)

        return self.fc_out(x)


def load_pic2word_mapping(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    mapping = IM2TEXT(
        embed_dim=768,
        middle_dim=512,
        output_dim=768,
        n_layer=2
    )

    state_dict = checkpoint["state_dict_img2text"]

    cleaned_state_dict = {}

    for key, value in state_dict.items():
        new_key = key

        if new_key.startswith("module."):
            new_key = new_key[len("module."):]

        cleaned_state_dict[new_key] = value

    mapping.load_state_dict(cleaned_state_dict)

    mapping = mapping.to(device)
    mapping.eval()

    return mapping
