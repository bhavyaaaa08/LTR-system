import pandas as pd
from itertools import combinations

df = pd.read_csv("data/raw/tickets.csv")

pairs = []

for a, b in combinations(df.itertuples(index=False), 2):

    if a.escalated != b.escalated:
        if a.escalated == 1:
            pairs.append((a.ticket_id, b.ticket_id, 1))
        else:
            pairs.append((b.ticket_id, a.ticket_id, 1))

    elif a.escalated == 1 and b.escalated == 1:
        if a.resolution_time_minutes > b.resolution_time_minutes:
            pairs.append((a.ticket_id, b.ticket_id, 1))
        elif b.resolution_time_minutes > a.resolution_time_minutes:
            pairs.append((b.ticket_id, a.ticket_id, 1))

    else:
        continue

pairs_df = pd.DataFrame(pairs, columns=[
    "ticket_id_A", "ticket_id_B", "label"
])

pairs_df.to_csv("data/processed/pairs.csv", index=False)

print(f"Generated {len(pairs_df)} ranking pairs")
