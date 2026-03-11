import torch
import torch.nn as nn


class PairwiseRankingLoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, score_A, score_B, label):
        """
        score_A: (batch,1)
        score_B: (batch,1)
        label: (batch,)
        """

        score_diff = score_A - score_B

        loss = self.loss_fn(score_diff.squeeze(), label)

        return loss