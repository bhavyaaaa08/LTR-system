import torch
from model.metadata_encoder import MetadataEncoder

encoder = MetadataEncoder()

sample = torch.tensor([
    [0.,0.,19.,2.,6.,1.,2.],
    [2.,2.,3.,1.,0.,0.,0.]
])

out = encoder(sample)

print(out.shape)