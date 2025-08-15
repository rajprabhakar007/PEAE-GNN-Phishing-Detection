# Folder: peae_gnn_phishing/src/evaluate.py

import torch
from torch_geometric.data import Data, DataLoader
from sklearn.metrics import classification_report
import pickle
from src.model import PEAEGNN


def evaluate():
    with open("data/processed_dataset.pkl", 'rb') as f:
        dataset, labels = pickle.load(f)

    # Convert to PyG Data
    data_list = []
    for (x, adj), y in zip(dataset, labels):
        edge_index = torch.tensor(adj.nonzero(), dtype=torch.long)
        x = torch.tensor(x, dtype=torch.float)
        y = torch.tensor([y], dtype=torch.long)
        data = Data(x=x, edge_index=edge_index, y=y)
        data_list.append(data)

    test_loader = DataLoader(data_list, batch_size=32)
    model = PEAEGNN(input_dim=data_list[0].num_node_features, hidden_dim=128, output_dim=2)
    model.load_state_dict(torch.load("model.pth"))
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in test_loader:
            out = model(batch.x, batch.edge_index, batch.batch)
            pred = out.argmax(dim=1)
            y_true.extend(batch.y.tolist())
            y_pred.extend(pred.tolist())

    print(classification_report(y_true, y_pred))
