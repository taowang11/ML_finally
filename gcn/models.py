import torch
from torch.nn import Linear, BatchNorm1d, Module, Sequential, ReLU
from torch_geometric.nn import GCNConv, global_mean_pool

class GCN(Module):
    """A simple GCN block for processing one graph."""
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.bn1 = BatchNorm1d(hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.bn2 = BatchNorm1d(hidden_channels)
        self.conv3 = GCNConv(hidden_channels, out_channels)
        self.bn3 = BatchNorm1d(out_channels)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index).relu()
        x = self.bn1(x)
        x = self.conv2(x, edge_index).relu()
        x = self.bn2(x)
        x = self.conv3(x, edge_index).relu()
        x = self.bn3(x)
        x = global_mean_pool(x, batch)
        return x

class GCNPredictor(Module):
    """The complete GCN model with two branches for drug and solvent."""
    def __init__(self, node_features, hidden_channels, graph_out_features):
        super(GCNPredictor, self).__init__()
        self.drug_gcn = GCN(node_features, hidden_channels, graph_out_features)
        self.solvent_gcn = GCN(node_features, hidden_channels, graph_out_features)
        
        self.regressor_head = Sequential(
            Linear(graph_out_features * 2 + 1, 128),
            ReLU(),
            Linear(128, 64),
            ReLU()
        )
        self.output_layer = Linear(64, 1)

    def forward(self, drug_data, solvent_data, temp, extract_features=False):
        drug_x = self.drug_gcn(drug_data.x, drug_data.edge_index, drug_data.batch)
        solvent_x = self.solvent_gcn(solvent_data.x, solvent_data.edge_index, solvent_data.batch)
        
        if temp.dim() == 1:
            temp = temp.unsqueeze(1)
        x = torch.cat([drug_x, solvent_x, temp], dim=1)
        
        features = self.regressor_head(x)
        if extract_features:
            return features
        return self.output_layer(features)
