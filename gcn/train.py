import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import sys
sys.path.append('.')
from gcn.models import GCNPredictor

def train_gcn_model(data_path, node_features):
    # Load the list of data objects directly
    dataset = torch.load(data_path)
    
    # Split data
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    
    # PyG's DataLoader can handle a list of Data objects
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GCNPredictor(node_features=node_features, hidden_channels=64, graph_out_features=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()

    print("Starting GCN model training...")
    for epoch in range(1, 51):
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            # When batching a list of dicts, PyG DataLoader creates a single Data object
            drug_graph = batch['drug_graph'].to(device)
            solvent_graph = batch['solvent_graph'].to(device)
            temp = batch['temperature'].to(device)
            solubility = batch['solubility'].to(device)
            
            optimizer.zero_grad()
            out = model(drug_graph, solvent_graph, temp)
            loss = criterion(out, solubility)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * drug_graph.num_graphs
        
        avg_loss = total_loss / len(train_loader.dataset)
        print(f"Epoch {epoch}, Average Loss: {avg_loss:.4f}")
        
    print("Training complete. Evaluating on test set...")
    model.eval()
    total_mse = 0
    with torch.no_grad():
        for batch in test_loader:
            drug_graph = batch['drug_graph'].to(device)
            solvent_graph = batch['solvent_graph'].to(device)
            temp = batch['temperature'].to(device)
            solubility = batch['solubility'].to(device)
            
            out = model(drug_graph, solvent_graph, temp)
            total_mse += F.mse_loss(out, solubility, reduction='sum').item()
            
    avg_mse = total_mse / len(test_loader.dataset)
    print(f"Mean Squared Error on test set: {avg_mse:.4f}")
    
    torch.save(model.state_dict(), 'gcn/saved_model.pth')
    print("GCN model saved to 'gcn/saved_model.pth'.")

if __name__ == '__main__':
    node_feature_count = 14 
    train_gcn_model('gcn/data.pt', node_feature_count)
