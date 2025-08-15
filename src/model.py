# Folder: peae_gnn_phishing/src/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_add_pool

class PEAEGNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(PEAEGNN, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.readout = self.rtm_readout
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = self.readout(x, batch)
        return self.classifier(x)

    def rtm_readout(self, x, batch, top_k=3):
        # Sort node embeddings in each graph, take mean of top k
        batch_size = batch.max().item() + 1
        out = []
        for i in range(batch_size):
            nodes = x[batch == i]
            norms = torch.norm(nodes, p=2, dim=1)
            topk = torch.topk(norms, min(top_k, nodes.size(0)), largest=True)[1]
            out.append(nodes[topk].mean(dim=0))
        return torch.stack(out, dim=0)
