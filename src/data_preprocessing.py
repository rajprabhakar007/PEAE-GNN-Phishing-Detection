# Folder: peae_gnn_phishing/src/data_preprocessing.py

import pandas as pd
import networkx as nx
from collections import defaultdict
import numpy as np
from tqdm import tqdm
import os
import pickle

# -----------------------------
# Load and clean dataset
# -----------------------------
def load_dataset(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=['from', 'to'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
    return df

# -----------------------------
# Create transaction graph
# -----------------------------
def build_graph(df):
    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(row['from'], row['to'], amount=row['amount'], timestamp=row['timestamp'])
    return G

# -----------------------------
# Feature augmentation for a node
# -----------------------------
def extract_features(G, center, K=2):
    ego = nx.ego_graph(G, center, radius=K, center=True, undirected=False)
    features = []
    for node in ego.nodes():
        in_edges = G.in_edges(node, data=True)
        out_edges = G.out_edges(node, data=True)

        Din = len(in_edges)
        Dout = len(out_edges)

        in_amounts = [d['amount'] for _, _, d in in_edges]
        out_amounts = [d['amount'] for _, _, d in out_edges]

        AF = lambda x: [np.max(x) if x else 0, np.min(x) if x else 0,
                        np.mean(x) if x else 0, np.median(x) if x else 0,
                        np.std(x) if x else 0, np.sum(x) if x else 0]

        MTin = max(in_amounts) / sum(in_amounts) if sum(in_amounts) > 0 else 0
        MTout = max(out_amounts) / sum(out_amounts) if sum(out_amounts) > 0 else 0

        RTin = len(set(u for u, _, _ in in_edges)) / Din if Din > 0 else 0
        RTout = len(set(v for _, v, _ in out_edges)) / Dout if Dout > 0 else 0

        if node == center:
            feats = [Din, Dout] + AF(in_amounts) + AF(out_amounts) + [MTin, MTout, RTin, RTout]
        else:
            feats = [Din, Dout]
        features.append(feats)

    features = np.array(features)
    return features, ego

# -----------------------------
# Build dataset of ego-graphs
# -----------------------------
def create_ego_graph_dataset(df, G, label_column='fromIsPhi', K=2):
    dataset = []
    labels = []
    accounts = set(df['from'].unique()) | set(df['to'].unique())

    print("Generating ego-graphs and features...")
    for acc in tqdm(accounts):
        try:
            label_df = df[df['from'] == acc]
            if label_df.empty:
                label_df = df[df['to'] == acc]
            label = int(label_df[label_column].iloc[0])

            X, ego = extract_features(G, acc, K)
            dataset.append((X, nx.to_numpy_array(ego)))
            labels.append(label)
        except:
            continue

    return dataset, labels

# -----------------------------
# Save processed data
# -----------------------------
def save_processed_data(dataset, labels, out_path):
    with open(out_path, 'wb') as f:
        pickle.dump((dataset, labels), f)


if __name__ == "__main__":
    df = load_dataset("../data/ethereum.csv")
    G = build_graph(df)
    dataset, labels = create_ego_graph_dataset(df, G)
    save_processed_data(dataset, labels, "../data/processed_dataset.pkl")
