import pandas as pd
import torch
from torch_geometric.data import Data
from rdkit import Chem
import numpy as np
from tqdm import tqdm
import sys
sys.path.append('.')

def get_atom_features(atom):
    # A simple feature set for atoms
    # Atom type, degree, formal charge, is in ring, is aromatic
    possible_atom_types = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P']
    features = [0] * (len(possible_atom_types) + 5)
    
    # One-hot encode atom type
    symbol = atom.GetSymbol()
    if symbol in possible_atom_types:
        features[possible_atom_types.index(symbol)] = 1
    else:
        features[len(possible_atom_types)] = 1 # 'Other' atom type
        
    # Other features
    features[len(possible_atom_types) + 1] = atom.GetDegree()
    features[len(possible_atom_types) + 2] = atom.GetFormalCharge()
    features[len(possible_atom_types) + 3] = 1 if atom.IsInRing() else 0
    features[len(possible_atom_types) + 4] = 1 if atom.GetIsAromatic() else 0
    
    return features

def get_bond_features(bond):
    # A simple feature set for bonds
    # Bond type
    bond_type = bond.GetBondType()
    bond_types = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE, 
                  Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]
    features = [0] * (len(bond_types) + 1)
    if bond_type in bond_types:
        features[bond_types.index(bond_type)] = 1
    else:
        features[len(bond_types)] = 1 # 'Other' bond type
    return features

def smiles_to_graph(smiles):
    """Converts a SMILES string to a PyTorch Geometric Data object."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Node features
    atom_features = [get_atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(atom_features, dtype=torch.float)

    # Edge index and edge features
    edge_indices = []
    edge_features = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        
        edge_indices.append((i, j))
        edge_indices.append((j, i)) # Edges are undirected
        
        bond_feats = get_bond_features(bond)
        edge_features.append(bond_feats)
        edge_features.append(bond_feats)

    if not edge_indices: # Handle molecules with no bonds (e.g., single atoms)
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 5), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

def preprocess_gcn_data(file_path):
    print("Loading data for GCN model preprocessing...")
    try:
        df = pd.read_csv(file_path, encoding='gbk')
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding='latin1')
    
    df.columns = df.columns.str.strip()
    
    processed_data = []
    
    print("Converting SMILES to graph data objects...")
    for _, row in tqdm(df.iterrows(), total=df.shape[0]):
        drug_smiles = row['Drug SMILES']
        solvent_smiles = row['Solvent SMILES']
        
        drug_graph = smiles_to_graph(drug_smiles)
        solvent_graph = smiles_to_graph(solvent_smiles)
        
        if drug_graph is None or solvent_graph is None:
            continue
            
        temperature = torch.tensor([row['Temperature']], dtype=torch.float)
        solubility = torch.tensor([row['Solubility_log10']], dtype=torch.float)
        
        processed_data.append({
            'drug_graph': drug_graph,
            'solvent_graph': solvent_graph,
            'temperature': temperature,
            'solubility': solubility
        })
        
    print(f"Successfully processed {len(processed_data)} data points.")
    print("Saving processed GCN data to 'gcn/data.pt'...")
    torch.save(processed_data, 'gcn/data.pt')
    print("GCN preprocessing complete.")

if __name__ == '__main__':
    preprocess_gcn_data('data/data_2025.csv')