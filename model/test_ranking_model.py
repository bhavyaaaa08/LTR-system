import torch
from model.ranking_model import RankingModel

model = RankingModel()

texts_A = [
    "Database connection timeout",
    "Login page error"
]

texts_B = [
    "Minor UI issue",
    "Cache miss warning"
]

meta_A = torch.tensor([
    [0.,0.,19.,2.,6.,1.,2.],
    [1.,0.,20.,3.,7.,1.,2.]
])

meta_B = torch.tensor([
    [3.,0.,11.,2.,1.,0.,1.],
    [2.,2.,3.,1.,0.,0.,0.]
])

score_A, score_B = model(texts_A, meta_A, texts_B, meta_B)

print(score_A.shape)
print(score_B.shape)