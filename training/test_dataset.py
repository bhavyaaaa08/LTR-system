from training.pairwise_dataset import PairwiseTicketDataset

dataset = PairwiseTicketDataset(
    tickets_csv="data/raw/tickets.csv",
    pairs_csv="data/processed/pairs.csv"
)

sample = dataset[0]

print(sample["text_A"])
print(sample["meta_A"])
print(sample["text_B"])
print(sample["meta_B"])
print("Label:", sample["label"])
