# Folder: peae_gnn_phishing/src/train.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data, DataLoader
from sklearn.model_selection import train_test_split
from src.model import PEAEGNN
import pickle


def train():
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

    train_data, test_data = train_test_split(data_list, test_size=0.2, random_state=42)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=32)

    model = PEAEGNN(input_dim=train_data[0].num_node_features, hidden_dim=128, output_dim=2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, 21):
        model.train()
        total_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = loss_fn(out, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch}, Loss: {total_loss / len(train_loader):.4f}")

    torch.save(model.state_dict(), "model.pth")
    print("Model training complete and saved as model.pth")
