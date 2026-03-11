import pandas as pd
import torch
from torch.utils.data import Dataset

class PairwiseTicketDataset(Dataset):
    def __init__(self, tickets_csv, pairs_csv):
        self.tickets_df = pd.read_csv(tickets_csv)
        self.pairs_df = pd.read_csv(pairs_csv)

        self.tickets_df.set_index("ticket_id", inplace=True)

        self.service_map = {
            "payments": 0,
            "auth": 1,
            "analytics": 2,
            "notifications": 3
        }

        self.env_map = {
            "prod": 0,
            "staging": 1,
            "dev": 2
        }

        self.load_map = {
            "low": 0,
            "medium": 1,
            "high": 2
        }

    def __len__(self):
        return len(self.pairs_df)

    def encode_metadata(self, row):
        """
        Encode structured + context features into a numeric tensor
        """
        features = [
            self.service_map[row["service"]],
            self.env_map[row["environment"]],
            row["hour_of_day"],
            row["day_of_week"],
            row["active_incidents"],
            row["recent_outage"],
            self.load_map[row["system_load"]],
        ]

        return torch.tensor(features, dtype=torch.float)

    def __getitem__(self, idx):
        pair = self.pairs_df.iloc[idx]

        id_A = pair["ticket_id_A"]
        id_B = pair["ticket_id_B"]
        label = pair["label"]

        row_A = self.tickets_df.loc[id_A]
        row_B = self.tickets_df.loc[id_B]

        sample = {
            "text_A": row_A["ticket_text"],
            "meta_A": self.encode_metadata(row_A),

            "text_B": row_B["ticket_text"],
            "meta_B": self.encode_metadata(row_B),

            "label": torch.tensor(label, dtype=torch.float)
        }

        return sample
