import torch
from model.text_encoder import TextEncoder

encoder = TextEncoder()
encoder.eval()

texts = [
    "Database connection timeout during checkout",
    "Minor UI alignment issue on settings page"
]

with torch.no_grad():
    embeddings = encoder(texts)

print(embeddings.shape)
