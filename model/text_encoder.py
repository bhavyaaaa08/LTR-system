import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

class TextEncoder(nn.Module):
    def __init__(self, model_name="distilbert-base-uncased", freeze=True):
        super().__init__()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)

        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.hidden_size = self.encoder.config.hidden_size

    def forward(self, texts):
        """
        texts: list of strings
        returns: tensor of shape (batch_size, hidden_size)
        """

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        encoded = {k: v.to(next(self.parameters()).device) for k, v in encoded.items()}

        outputs = self.encoder(**encoded)

        cls_embedding = outputs.last_hidden_state[:, 0, :]

        return cls_embedding
