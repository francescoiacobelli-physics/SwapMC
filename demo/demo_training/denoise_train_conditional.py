#!/usr/bin/env python3
"""
Training script for a neural network denoiser model using PyTorch Geometric.
The model is designed to work with atomic structures and implements the NequIP architecture.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import ase.io
import warnings
import math
from ase.neighborlist import primitive_neighbor_list
from torch_geometric.data import Data, Dataset
from sklearn.preprocessing import LabelEncoder
from torch_geometric.loader import DataLoader
from torch import nn
from functools import partial
from graphite.nn.basis import bessel
from graphite.nn.models.e3nn_nequip import NequIP_CoolingRateEmbed
from graphite.transforms import RattleParticles, DownselectEdges
from tqdm.notebook import trange
import time

# Suppress specific warnings
warnings.filterwarnings('ignore', category=UserWarning, message='TypedStorage is deprecated')
warnings.filterwarnings("ignore", category=UserWarning, module='torch.jit._check')

import torch
from torch_geometric.transforms import BaseTransform


class RelativeDownselectEdges(BaseTransform):
    """Given a particle data with a set of edges/bonds, downselect the edges
    shorter than rc_rel * sigma_ij
    Requires data.diam of shape [N].
    """
    def __init__(self, rc_rel, eps, cell=None):
        super().__init__()
        self.rc_rel = rc_rel
        self.eps = eps
        self.cell = cell

    def __call__(self, data):
        edge_index, edge_attr = data.edge_index, data.edge_attr
        i, j = edge_index

        # edge_attr expected: [dx, dy, dz, ...]
        r = edge_attr[:, :3].norm(dim=1)
        sigma_ij = 0.5 * (data.diam[i] + data.diam[j]) * (1 - self.eps*torch.abs(data.diam[i] - data.diam[j]))
        mask = r <= self.rc_rel * sigma_ij

        data.edge_index = edge_index[:, mask]
        data.edge_attr  = edge_attr[mask]
        return data

    def forward(self, data):     # ⭐ REQUIRED FOR PyG
        return self.__call__(data)

    def __repr__(self):
        return f'{self.__class__.__name__}(rc_rel={self.rc_rel})'

def ase_graph(data, cutoff):
    """Convert atomic structure to graph representation."""
    i, j, D = primitive_neighbor_list('ijD', cutoff=cutoff, pbc=data.pbc, 
                                    cell=data.cell, positions=data.pos.numpy(), 
                                    numbers=data.numbers)
    data.edge_index = torch.tensor(np.stack((i, j)), dtype=torch.long)
    data.edge_attr = torch.tensor(D, dtype=torch.float)
    return data

def read_xyz_config(path, T, has_label=False, diam_is_radius=False, rho=1.0, frame=0):
    """Legge un frame xyz e restituisce un dict per PeriodicGlassDataset."""
    with open(path) as f:
        lines = f.read().splitlines()

    N = int(lines[0].split()[0])
    start = frame * (N + 2)               # frame successivi: N + 2 righe ciascuno
    comment = lines[start + 1]
    rows = lines[start + 2 : start + 2 + N]

    data = np.array([[float(x) for x in row.split()[1:]] if has_label
                     else [float(x) for x in row.split()] for row in rows])
    pos = data[:, :3]
    sigma = data[:, -1] * (2.0 if diam_is_radius else 1.0)
 
    L = (N / rho) ** (1.0 / 3.0)
    pos = pos % L                         # riporta le particelle dentro la scatola
    return {'pos': pos, 'L': L, 'sigma': sigma, 'T': T}


def build_configs(files_and_T, **kwargs):
    """files_and_T: lista di (path, T), oppure dict {path: T}."""
    items = files_and_T.items() if isinstance(files_and_T, dict) else files_and_T
    configs = [read_xyz_config(path, T, **kwargs) for path, T in items]

    all_sigma = np.concatenate([c['sigma'] for c in configs])
    print(f'{len(configs)} configurazioni, N = {[len(c["sigma"]) for c in configs][:3]}...')
    print(f'sigma in [{all_sigma.min():.3f}, {all_sigma.max():.3f}], '
          f'media {all_sigma.mean():.3f}')
    return configs

class PeriodicGlassDataset(Dataset):
    """configs: lista di dict {'pos': [N,3], 'L': float, 'sigma': [N], 'T': float}"""

    def __init__(self, configs, large_cutoff, duplicate=128):
        super().__init__(None, transform=None, pre_transform=None)
        self.dataset = []
        count = 0
        print(f'Building dataset with large_cutoff={large_cutoff}...')
        for c in configs:
            N = len(c['sigma'])
            atoms = ase.Atoms(numbers=np.ones(N, dtype=int), positions=c['pos'],
                              cell=[c['L']] * 3, pbc=True)
            data = Data(
                diam        = torch.tensor(c['sigma']).float(),
                pos          = torch.tensor(atoms.positions).float(),
                cell         = atoms.cell,
                pbc          = atoms.pbc,
                numbers      = atoms.numbers,   # fittizio, serve solo a ase_graph
                cooling_rate = torch.tensor([np.log10(c['T'])]).float(),
            )
            self.dataset.append(ase_graph(data, large_cutoff))
            print(f'[{count+1}/{len(configs)}] N={N}, T={c["T"]:.4f}, sigma=[{c["sigma"].min():.3f}, {c["sigma"].max():.3f}]')
            count += 1
        self.dataset = [d.clone() for d in self.dataset for _ in range(duplicate)]

    def len(self):
        return len(self.dataset)

    def get(self, idx):
        return self.dataset[idx]

class GaussianBasis(nn.Module):
    """Soft one-hot: x [..] -> [.., n_basis]"""
    def __init__(self, x_min: float, x_max: float, n_basis: int = 16):
        super().__init__()
        centers = torch.linspace(x_min, x_max, n_basis)
        self.register_buffer("centers", centers)
        self.width = float(centers[1] - centers[0])

    def forward(self, x):
        d = (x.unsqueeze(-1) - self.centers) / self.width
        return torch.exp(-0.5 * d**2)


class SigmaNodeEmbedding(nn.Module):
    """
    Sostituisce l'embedding one-hot della specie.
    sigma: [N] -> feature scalari [N, out_dim], da trattare come irreps `out_dim x 0e`.
    """
    def __init__(self, sigma_min, sigma_max, n_basis=16, hidden=64, out_dim=64,
                 use_log=True):
        super().__init__()
        self.use_log = use_log
        lo, hi = (math.log(sigma_min), math.log(sigma_max)) if use_log \
                 else (sigma_min, sigma_max)
        self.basis = GaussianBasis(lo, hi, n_basis) 
        self.mlp = nn.Sequential(
            nn.Linear(n_basis, hidden), nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, sigma):
        x = torch.log(sigma) if self.use_log else sigma
        return self.mlp(self.basis(x))

class InitialEmbedding(nn.Module):
    def __init__(self, sigma_min, sigma_max, eps, rc_rel):
        super().__init__()
        self.rc_rel, self.sigma_max , self.eps = rc_rel, sigma_max, eps
        self.embed_node_x = SigmaNodeEmbedding(sigma_min, sigma_max, n_basis=16, hidden=32, out_dim=8)
        self.embed_node_z = SigmaNodeEmbedding(sigma_min, sigma_max, n_basis=16, hidden=32, out_dim=8)

    def forward(self, data):
        data.h_node_x = self.embed_node_x(data.diam)
        data.h_node_z = self.embed_node_z(data.diam)

        i, j = data.edge_index
        r = data.edge_attr.norm(dim=-1)
        sij = 0.5 * (data.diam[i] + data.diam[j]) * (1 - self.eps*torch.abs(data.diam[i] - data.diam[j]))
        data.h_edge = torch.cat([
            bessel(r,       start=0.0, end=self.rc_rel * self.sigma_max, num_basis=8),
            bessel(r / sij, start=0.0, end=self.rc_rel,                  num_basis=8),
        ], dim=-1)
        return data

def loss_fn(model, data):
    """Calculate MSE loss between predicted and actual displacement."""
    # Get only the first cooling rate for each batch item
    cooling_rates = data.cooling_rate
    
    # Since the same cooling rate applies to all nodes in a structure,
    # we only need to pass one value per batch
    pred_dx = model(data, cooling_rates)
    return torch.nn.functional.mse_loss(pred_dx, data.dx)

def train(loader, model, optimizer, device, rattle_particles, downselect_edges, PIN_MEMORY, ACCUM):
    """Training loop for one epoch."""
    start_time = time.time()
    model.train()
    total_loss = torch.zeros((), device=device)
    n_batches = len(loader)
    optimizer.zero_grad(set_to_none=True)
    for i, data in enumerate(loader):
        data = data.to(device, non_blocking=PIN_MEMORY)
        data = rattle_particles(data)
        data = downselect_edges(data)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = loss_fn(model, data)
        (loss / ACCUM).backward()
        if (i + 1) % ACCUM == 0 or (i + 1) == n_batches:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        total_loss += loss.detach()

    epoch_time = time.time() - start_time
    return total_loss.item() / n_batches, epoch_time

@torch.no_grad()
def test(loader, model, device, rattle_particles, downselect_edges, PIN_MEMORY):
    model.eval()
    total_loss = 0.0
    for data in loader:
        data = data.to(device, non_blocking=PIN_MEMORY)
        data = rattle_particles(data)
        data = downselect_edges(data)
        loss = loss_fn(model, data)  # This calls your modified loss_fn which includes cooling_rate
        total_loss += loss.item()
    return total_loss / len(loader)

def set_gpu(gpu_id):
    """Set PyTorch to use a specific GPU."""
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)

# Main function
def main():
    # === Main configuration parameter ===
    gpu_id = 0              # adjustable based on your device.
    PIN_MEMORY  = True      # related to optimization for training, revert to False if you see any issues.
    NUM_WORKERS = 0         # related to optimization for training, revert to 1 if you see any issues.
    BATCH_SIZE  = 4         # adjust so that each minibatch fits in the (GPU) memory.
    ACCUM = 4               # adjust gradient accumulation to fit in GPU memory (recommend 4).
    LARGE_CUTOFF = 2        # bigger than RC_REL * sigma_max, to ensure all neighbors are included before downselection.
    RC_REL      = 2.5       # relative cutoff for downselecting edges, adjustable as a hyperparameter.
    LEARN_RATE  = 2e-4      # adjustable as a hyperparameter.
    NUM_UPDATES = 100000     # need to see convergence in loss plot (more or less).
    NUM_NEIGHBORS = 110     # average number of neighbors per particle within the cutoff, better to measure it from data.
    NUM_COPIES = 36        # duplicate each configuration to increase dataset size, adjustable.
    EPS_NONADD = 0.2        # non-additivity parameter for downselecting edges
    train_ratio = 0.9       # adjustable.
    sigma_max_value = 0.5   # rattling noise level, adjustable as a hyperparameter.
    path_save_loss_fig = './loss_figure.png'        
    path_save_model = '../model/cond_0.3K-0.062K_v2.pt'  

    # ==== Load data ====
    files_and_T = [
        (f'../../swap_runs/T{T}/rep{k}/final.xyz', T)
        for T in [0.3000, 0.2500, 0.1750, 0.1500, 0.1250, 0.1000, 0.0920, 0.0830, 0.0750, 0.0730, 0.0710, 0.0680, 0.0660, 0.0640, 0.0620]          # le tue temperature
        for k in range(22)
    ]
    # ====================

    # Prepare dataset
    configs = build_configs(files_and_T)
    dataset = PeriodicGlassDataset(configs, large_cutoff=LARGE_CUTOFF, duplicate=NUM_COPIES)
    print(f'Dataset size: {len(dataset)} samples.')

    sigma_min = min(c['sigma'].min() for c in configs)
    sigma_max = max(c['sigma'].max() for c in configs)

    model = NequIP_CoolingRateEmbed(
        init_embed     = InitialEmbedding(sigma_min=sigma_min, sigma_max=sigma_max, eps=EPS_NONADD, rc_rel=RC_REL),
        irreps_node_x  = '8x0e',
        irreps_node_z  = '8x0e',
        irreps_hidden  = '64x0e + 32x1e',
        irreps_edge    = '4x0e + 4x1e + 2x2e',
        irreps_out     = '1x1e',
        num_convs      = 3,
        radial_neurons = [16, 64],
        num_neighbors  = NUM_NEIGHBORS
    )
    
    # Setup transformations
    rattle_particles = RattleParticles(sigma_max=sigma_max_value)
    downselect_edges = RelativeDownselectEdges(rc_rel=RC_REL, eps=EPS_NONADD)
    
    

    # train valid split
    num_train = int(train_ratio * len(dataset))
    num_valid = len(dataset) - num_train
    ds_train, ds_valid = torch.utils.data.random_split(dataset, [num_train, num_valid])
    
    # Create dataloaders
    train_loader = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    valid_loader = DataLoader(ds_valid, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    
    # Training setup
    num_samples = len(dataset)
    num_epochs = int(NUM_UPDATES/(num_samples/BATCH_SIZE))
    print(f'{num_epochs} epochs needed to update the model {NUM_UPDATES} times.')
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARN_RATE)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_gpu(gpu_id)
    model.to(device)
    
    # Training loop
    L_train, L_valid = [], []
    total_start_time = time.time()
    total_training_time = 0
    
    for epoch in range(num_epochs):
        train_loss, epoch_time = train(train_loader, model, optimizer, device, 
                                     rattle_particles, downselect_edges, PIN_MEMORY, ACCUM)
        valid_loss = test(valid_loader, model, device, 
                         rattle_particles, downselect_edges, PIN_MEMORY)
        total_training_time += epoch_time
        
        L_train.append(train_loss)
        L_valid.append(valid_loss)
        print(f'Epoch [{epoch+1}/{num_epochs}] '
          f'Train Loss: {train_loss:.4f}, '
          f'Valid Loss: {valid_loss:.4f}, '
          f'Time: {epoch_time:.2f}s')
    
    total_time = time.time() - total_start_time
    print(f'\nTraining completed:')
    print(f'Total training time: {total_time:.2f} seconds ({total_time/3600:.2f} hours)')
    print(f'Average time per epoch: {total_training_time/num_epochs:.2f} seconds')

    # Save model
    torch.save(model, path_save_model)

    # Plot results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3))
    ax1.plot(L_train, label='train')
    ax1.plot(L_valid, label='valid')
    ax1.set_ylabel('Loss')
    ax1.set_xlabel('Epochs')
    ax1.legend()
    
    ax2.semilogy(L_train, label='train')
    ax2.semilogy(L_valid, label='valid')
    ax2.set_xlabel('Epochs')
    ax2.legend()
    plt.show()
    plt.savefig(path_save_loss_fig, bbox_inches='tight', dpi=300)
    
    

if __name__ == '__main__':
    main()