import torch
from torch.utils.data import DataLoader

from training.pairwise_dataset import PairwiseTicketDataset
from model.ranking_model import RankingModel
from training.ranking_loss import PairwiseRankingLoss



BATCH_SIZE = 4
EPOCHS = 5
LR = 1e-3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



dataset = PairwiseTicketDataset(
    tickets_csv="data/raw/tickets.csv",
    pairs_csv="data/processed/pairs.csv"
)

loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)



model = RankingModel().to(DEVICE)

loss_fn = PairwiseRankingLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR
)



for epoch in range(EPOCHS):

    total_loss = 0

    for batch in loader:

        text_A = batch["text_A"]
        text_B = batch["text_B"]

        meta_A = batch["meta_A"].to(DEVICE)
        meta_B = batch["meta_B"].to(DEVICE)

        label = batch["label"].to(DEVICE)

        optimizer.zero_grad()

        score_A, score_B = model(
            text_A,
            meta_A,
            text_B,
            meta_B
        )

        loss = loss_fn(score_A, score_B, label)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)

    print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f}")


torch.save(model.state_dict(), "ranking_model.pt")

print("Model saved to ranking_model.pt")