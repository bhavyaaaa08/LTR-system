import torch
import torch.nn as nn


class MetadataEncoder(nn.Module):

    def __init__(self, input_dim=7, hidden_dim=32, output_dim=64):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU()
        )

        self.output_dim = output_dim

    def forward(self, metadata):
        """
        metadata shape:
        (batch_size, 7)

        output:
        (batch_size, 64)
        """
        return self.network(metadata)