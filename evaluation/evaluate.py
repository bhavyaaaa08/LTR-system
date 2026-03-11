import torch
import pandas as pd

from model.ranking_model import RankingModel


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def dcg(scores):
    scores = scores.float()
    dcg_val = 0
    for i, s in enumerate(scores):
        dcg_val += (2**s - 1) / torch.log2(torch.tensor(i + 2.0))
    return dcg_val


def ndcg(true_scores, predicted_scores):

    sorted_idx = torch.argsort(predicted_scores, descending=True)

    ranked_true = true_scores[sorted_idx]

    ideal_true = torch.sort(true_scores, descending=True).values

    dcg_val = dcg(ranked_true)
    idcg_val = dcg(ideal_true)

    return (dcg_val / idcg_val).item()


def evaluate():

    tickets = pd.read_csv("data/raw/tickets.csv")

    model = RankingModel().to(DEVICE)
    model.eval()

    texts = tickets["ticket_text"].tolist()

    service_map = {
        "payments": 0,
        "auth": 1,
        "analytics": 2,
        "notifications": 3,
    }

    env_map = {
        "prod": 0,
        "staging": 1,
        "dev": 2,
    }

    load_map = {
        "low": 0,
        "medium": 1,
        "high": 2,
    }

    tickets["service"] = tickets["service"].map(service_map)
    tickets["environment"] = tickets["environment"].map(env_map)
    tickets["system_load"] = tickets["system_load"].map(load_map)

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
        ].values,
        dtype=torch.float,
    ).to(DEVICE)

    with torch.no_grad():
        scores = model.encode_ticket(texts, metadata).squeeze()

    true_scores = torch.tensor(
        tickets["escalated"].values,
        dtype=torch.float
    )

    metric = ndcg(true_scores, scores.cpu())

    print("NDCG:", metric)


if __name__ == "__main__":
    evaluate()