import torch
import pandas as pd

from model.ranking_model import RankingModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = RankingModel().to(DEVICE)

tickets = pd.read_csv("data/raw/tickets.csv")

texts = tickets["ticket_text"].tolist()[:5]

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
    ].replace({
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
    }).values[:5],
    dtype=torch.float
).to(DEVICE)

with torch.no_grad():

    mean, std = model.predict_with_uncertainty(texts, metadata)

print("Mean scores:", mean.squeeze())
print("Uncertainty:", std.squeeze())