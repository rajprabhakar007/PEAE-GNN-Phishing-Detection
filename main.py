# main.py

from src.data_preprocessing import load_dataset, build_graph, create_ego_graph_dataset, save_processed_data
from src.train import train
from src.evaluate import evaluate
import os

if __name__ == '__main__':
    if not os.path.exists("data/processed_dataset.pkl"):
        print("Preprocessing dataset...")
        df = load_dataset("data/ethereum.csv")
        G = build_graph(df)
        dataset, labels = create_ego_graph_dataset(df, G)
        save_processed_data(dataset, labels, "data/processed_dataset.pkl")
    
    print("\nTraining the PEAE-GNN model...")
    train()

    print("\nEvaluating the model...")
    evaluate()
