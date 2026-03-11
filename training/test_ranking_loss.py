import torch
from training.ranking_loss import PairwiseRankingLoss

loss_fn = PairwiseRankingLoss()

score_A = torch.tensor([[3.0],[4.0]])
score_B = torch.tensor([[1.0],[2.0]])

labels = torch.tensor([1.,1.])

loss = loss_fn(score_A, score_B, labels)

print(loss)