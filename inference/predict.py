import torch
import pandas as pd

from model.ranking_model import RankingModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


model = RankingModel().to(DEVICE)
model.load_state_dict(torch.load("ranking_model.pt", map_location=DEVICE))

model.eval()


tickets = pd.read_csv("data/raw/tickets.csv")

texts = tickets["ticket_text"].tolist()[:5]

tickets = tickets.replace({
    "payments":0,
    "auth":1,
    "analytics":2,
    "notifications":3,
    "prod":0,
    "staging":1,
    "dev":2,
    "low":0,
    "medium":1,
    "high":2
})

metadata = torch.tensor(
    tickets[
        [
            "service",
            "environment",
            "hour_of_day",
            "day_of_week",
            "active_incidents",
            "recent_outage",
            "system_load",
        ]
    ].values[:5],
    dtype=torch.float
).to(DEVICE)


with torch.no_grad():
    mean, std = model.predict_with_uncertainty(texts, metadata)

scores = mean.squeeze().cpu().numpy()
uncertainty = std.squeeze().cpu().numpy()


print("\nTicket ranking:\n")

results = list(zip(texts, scores, uncertainty))
results.sort(key=lambda x: x[1], reverse=True)

for i, (ticket, score, unc) in enumerate(results, 1):
    print(f"{i}. {ticket}")
    print(f"   score: {score:.4f} ± {unc:.4f}\n")