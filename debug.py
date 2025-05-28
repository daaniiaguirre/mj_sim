import torch

device = torch.device("cuda:0")

torch.randn(size=(2,2), device=device)