import torch
from torch.utils.cpp_extension import load

ext = load(name="rmsnorm_cuda", sources=["rmsnorm.cu"])

x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
weight = torch.ones(4096, device="cuda", dtype=torch.float16)
out = ext.forward(x, weight, 1e-6)