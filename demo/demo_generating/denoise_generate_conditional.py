import torch
from torch import device, nn
import math
import numpy as np
import matplotlib.pyplot as plt
import ase.io
from ase.neighborlist import primitive_neighbor_list
from pathlib import Path
from functools import partial
from sklearn.preprocessing import LabelEncoder
from tqdm.notebook import trange
from torch_geometric.data import Data, Dataset
from graphite.nn.basis import bessel
from graphite.transforms import RattleParticles, DownselectEdges
import time
import warnings
warnings.filterwarnings('ignore', category=UserWarning, message='TypedStorage is deprecated')

# Global constants
CUTOFF = 2  # Cutoff distance for neighbor list in ASE units (angstroms). Same valor used in training.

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

# Compute the ase_graph and move to GPU
def ase_graph_gpu(data, cutoff):
    """GPU-optimized graph creation with proper shape handling"""
    # Compute neighbor list (still needs CPU as it's ASE-dependent)
    pos_cpu = data.pos.cpu().numpy()
    cell_cpu = data.cell.cpu().numpy() if torch.is_tensor(data.cell) else data.cell
    
    i, j, D = primitive_neighbor_list('ijD', 
                                    cutoff=cutoff, 
                                    pbc=data.pbc, 
                                    cell=cell_cpu, 
                                    positions=pos_cpu, 
                                    numbers=data.numbers)
    
    # Move to GPU directly without concatenation
    device = data.pos.device
    data.edge_index = torch.from_numpy(np.stack((i, j))).to(device).long()
    data.edge_attr = torch.from_numpy(D).to(device).float()
    
    return data

def set_gpu(gpu_id):
    """Set PyTorch to use a specific GPU."""
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)


@torch.no_grad()
def denoise_snapshot_with_noise_gpu(atoms, diameters, model, temperature, scale=1.0, steps=8, max_sigma_for_denoising=0.1):
    device = next(model.parameters()).device
    print(f"Running denoising on device: {device}")
    print(f"Target temperature: {temperature} K")
    
    # Pre-compute sigma values for all steps
    sigmas = torch.linspace(max_sigma_for_denoising, 0.001, steps).to(device)
    
    # Initialize data on GPU in one go
    diam = torch.tensor(diameters, device=device).float()
    pos = torch.tensor(atoms.positions, device=device).float() * scale
    cell = torch.tensor(atoms.cell, device=device).float() * scale
    
    # Log transform the temperature
    log_temperature = torch.tensor([np.log10(temperature)], device=device).float()
    
    data = Data(
        diam=diam,
        pos=pos,
        cell=cell,
        pbc=atoms.pbc,
        numbers=atoms.numbers,
        cooling_rate=log_temperature,
        batch=torch.zeros(len(diam), dtype=torch.long, device=device)
    )
    data.num_graphs = 1
    
    # Pre-allocate memory for trajectory - store only final positions on CPU
    pos_traj = [atoms.positions]
    sigma_min = 0.001

    # denoising loop
    for i, sigma in enumerate(sigmas, 1):
        data = ase_graph_gpu(data, cutoff=CUTOFF)
        # Apply noise and compute displacement
        noise_scale = torch.empty_like(data.pos).uniform_(sigma_min, sigma.item())
        noise = torch.randn_like(data.pos) * noise_scale
        data.dx = noise
        disp = model(data, data.cooling_rate) + data.dx
        data.pos.sub_(disp) # Update positions (in-place to save memory)
        
        # Transfer only when needed - store in CPU
        if i % 50 == 0 or i == steps:  
            pos_traj.append((data.pos.cpu() / scale).numpy())
            
        # Print progress
        print(f"Progress: {i}/{steps} steps (sigma = {sigma.item():.6f})", flush=True)
    
    return pos_traj

@torch.no_grad()
def denoise_snapshot_gpu(atoms, diameters, model, temperature, scale=1.0, steps=8):
    # Get the device from the model
    device = next(model.parameters()).device
    print(f"Running denoising on device: {device}")
    print(f"Target temperature: {temperature} K")
    
    # Log transform the temperature
    log_temperature = torch.tensor([np.log10(temperature)], device=device).float()

    diam = torch.tensor(diameters, device=device).float()
    # Convert to PyG format and move to GPU immediately
    
    data = Data(
        diam=diam,
        pos=torch.tensor(atoms.positions, device=device).float(),
        cell=torch.tensor(atoms.cell, device=device).float(),
        pbc=atoms.pbc,
        numbers=atoms.numbers,
        cooling_rate=log_temperature,
        batch=torch.zeros(len(diam), dtype=torch.long, device=device)
    )
    data.num_graphs = 1
    
    # Scale
    data.pos *= scale
    data.cell *= scale
    
    # Denoising trajectory - store only initial position
    pos_traj = [atoms.positions]
    
    # Process each step
    for i in range(1, steps + 1):
        # Use the GPU-optimized graph creation
        data = ase_graph_gpu(data, cutoff=CUTOFF)
        gpu_disp = model(data, data.cooling_rate)
        data.pos.sub_(gpu_disp)
        
        # Transfer only periodically to save memory
        if i % 50 == 0 or i == steps:
            pos_traj.append((data.pos.cpu() / scale).numpy())
        
        # Print progress
        print(f"Progress: {i}/{steps} steps", flush=True)
    
    return pos_traj

def main(temperature, file_num = None):
    start_time = time.time() 

   # === Change here ===#
    gpu_id = 0
    set_gpu(gpu_id)
    device = torch.device('cpu')   # carico su CPU, poi sposto su GPU

    _orig_jit_load = torch.jit.load
    def _jit_load_patched(f, map_location=None, *args, **kwargs):
        return _orig_jit_load(f, map_location=device, *args, **kwargs)
    torch.jit.load = _jit_load_patched
    try:
        model = torch.load('../model/cond_0.3K-0.062K_v1.pt',
                       map_location=device, weights_only=False)
    finally:
        torch.jit.load = _orig_jit_load   # ripristina l'originale

    target_temperature = temperature
    model = model.to('cuda')

    if file_num == None:
        TEST_FNAME = f'./random_configs/config_000000.extxyz'
        OUTPUT_FNAME = f'./gen_data/prova_{temperature}k_000000.extxyz'
    else:
        TEST_FNAME = f'./random_configs/config_{file_num:06d}.extxyz'
        OUTPUT_FNAME = f'./gen_data/denoised_{temperature}k_{file_num:06d}.extxyz'

    # ===================#

    noisy_atoms = ase.io.read(TEST_FNAME)
    diameters = noisy_atoms.arrays["sigma"]

    pos_traj = denoise_snapshot_with_noise_gpu(
        noisy_atoms, diameters, model,
        temperature=target_temperature,
        scale=1.0, steps=2900, max_sigma_for_denoising=1.0
    )

    a = ase.Atoms(
        symbols=noisy_atoms.get_chemical_symbols(),
        positions=pos_traj[-1],
        cell=noisy_atoms.cell,
        pbc=True
    )
    pos_traj_2 = denoise_snapshot_gpu(a, diameters, model, temperature=target_temperature, scale=1.0, steps=100)
    pos_traj.extend(pos_traj_2)
    denoising_traj = [
        ase.Atoms(
            symbols=noisy_atoms.get_chemical_symbols(),
            positions=pos,
            cell=noisy_atoms.cell,
            pbc=True
        )
        for pos in pos_traj
    ]
    for atoms in denoising_traj:
        atoms.wrap()
    ase.io.write(OUTPUT_FNAME, denoising_traj[-1])

    end_time = time.time()
    elapsed_minutes = (end_time - start_time) / 60
    print(f"\n✅ Total runtime: {elapsed_minutes:.2f} minutes ({elapsed_minutes/60:.2f} hours)")


if __name__ == "__main__":
   #  temperatures= [0.3000, 0.1750, 0.1250, 0.0920, 0.0750, 0.0710, 0.0660, 0.0620]
    temperatures =  [0.2500 0.1500, 0.1000, 0.0830, 0.0730, 0.0680, 0.0640]
    count = 0
    for temperature in temperatures:
        print(f"\n======== Starting denoising with temperature: {temperature} K ========")
        for n in range(6):
            print(f"\n==== Sample {n+count} for temperature {temperature} K ====")
            main(temperature, n+count)
        count += 6

""" if __name__ == "__main__":
    main(temperature=0.1) """