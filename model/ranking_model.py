import torch
import torch.nn as nn

from model.text_encoder import TextEncoder
from model.metadata_encoder import MetadataEncoder


class RankingModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.text_encoder = TextEncoder()
        self.meta_encoder = MetadataEncoder()

        fusion_input_dim = (
            self.text_encoder.hidden_size +
            self.meta_encoder.output_dim
        )

        self.ranking_head = nn.Sequential(
            nn.Linear(fusion_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(256, 64),
            nn.ReLU(),

            nn.Linear(64, 1) 
        )

    def encode_ticket(self, texts, metadata):
        """
        Encode one set of tickets
        """

        text_emb = self.text_encoder(texts)
        meta_emb = self.meta_encoder(metadata)

        combined = torch.cat([text_emb, meta_emb], dim=1)

        score = self.ranking_head(combined)

        return score

    def forward(self, text_A, meta_A, text_B, meta_B):
        """
        Forward pass for pairwise ranking
        """

        score_A = self.encode_ticket(text_A, meta_A)
        score_B = self.encode_ticket(text_B, meta_B)

        return score_A, score_B
    

    def predict_with_uncertainty(self, texts, metadata, n_samples=20):
        """
        Monte Carlo Dropout inference
        """

        self.train() 
        preds = []

        for _ in range(n_samples):

            scores = self.encode_ticket(texts, metadata)

            preds.append(scores.detach())

        preds = torch.stack(preds)

        mean = preds.mean(dim=0)
        std = preds.std(dim=0)

        return mean, std