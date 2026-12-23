"""Test arms of the simulation (recon_simulated_linear.py): changes to the ground truth or the reconstruction that
test what CTracks depends on (ablation and robustness runs of the paper, Table S1, SI S4 and S7). The simulation script
calls the hooks of `TestArms`; without arms they do nothing.

Arms (set SIM_ARMS in recon_simulated_linear.py):
  no_insert        no particle insertion
  no_shake         no stochastic perturbation
  no_propagate     fresh random initialisation every rotation instead of carrying the previous rotation forward
  true_shape       attenuation fixed at the true value (the radius always is)
  bg_tmin          subtract the per-angle temporal minimum of the ground-truth sinograms, as on real data; it contains
                   particle residue
  bg_tmin_noise    as bg_tmin, with the particles made invisible in the minimum, so it contains no residue
  mismatch         projections that differ from the reconstruction model: radius and attenuation +-30% per particle, no
                   sub-pixel integration, detector blur, signal-dependent noise and a shifted centre of rotation, which
                   the reconstruction fits
  mismatch_fixcor  with mismatch: do not fit the centre of rotation
  matrix           add the projected solid phase of the pore mask, with the extra photon noise behind it, and subtract a
                   particle-free temporal minimum
"""
import collections

import numpy as np
import torch
from torch.nn.functional import conv2d, pad

from ctrex.optimization import samplers
from ctrex.projectors import RayTraceCTSimulation, SequentialCTModule
from ctrex.sample_description.PoreMaskFunctions import PoreMaskPlain
from ctrex.sample_description.sample_component import SampleComponent, tm, sm
from ctrex.utils import datasets as dl, ct_setup as cs

ARMS = {"no_insert", "no_shake", "no_propagate", "true_shape", "bg_tmin", "bg_tmin_noise", "mismatch", "mismatch_fixcor",
        "matrix"}
# mismatch arm
SHAPE_SPREAD = 0.3      # +- fraction of the true radius and attenuation
COR_OFFSET = 1          # detector pixels, integer
BLUR_SIGMA = 0.5        # detector pixels
COR_FIT_LR = 0.05       # learning rate of the centre of rotation
# matrix arm: 90th percentile of the matrix line integrals, about 40x the peak signal of a simulated particle (0.010)
MATRIX_P90 = 0.40


class TestArms:
    """The hooks called by the simulation script."""

    def __init__(self, arms, noise_background, subset_size, device):
        arms = set(arms)
        assert arms <= ARMS, f"unknown arms {arms - ARMS}"
        self.background_mean = noise_background["background_mean"]
        self.background_std = noise_background["background_std"]
        self.subset_size, self.device = subset_size, device
        self.shake = "no_shake" not in arms
        self.insert = "no_insert" not in arms
        self.propagate = "no_propagate" not in arms
        self.true_shape = "true_shape" in arms
        self.mismatch = "mismatch" in arms
        self.fit_cor = self.mismatch and "mismatch_fixcor" not in arms
        self.cor_shift = COR_OFFSET if self.mismatch else 0
        self.gt_shape = dict(shape_spread=SHAPE_SPREAD, supersample=1) if self.mismatch else {}
        self.subtract_minimum = bool(arms & {"bg_tmin", "bg_tmin_noise", "matrix"})
        self.particle_free_minimum = bool(arms & {"bg_tmin_noise", "matrix"})
        self.add_matrix = "matrix" in arms
        self.matrix = None
        print(f"SIM_ARMS: {sorted(arms)}")

    def prepare(self, solid, sino_params):
        """Once, before the first rotation: project the solid phase of the pore mask (matrix arm)."""
        if self.add_matrix:
            self.matrix = project_matrix(solid, sino_params, self.subset_size, self.device)

    @torch.no_grad()
    def corrupt(self, sinogram):
        """Change a ground-truth sinogram in place (mismatch and matrix arms)."""
        if self.mismatch:
            blur_and_add_signal_noise(sinogram, self.background_mean, self.background_std, self.subset_size)
            shift = self.cor_shift   # moving the sinogram along u is a shift of the centre of rotation
            sino = sinogram.sinograms
            sino[..., shift:] = sino[..., :-shift].clone()
            sino[..., :shift] = self.background_mean
        if self.matrix is not None:   # noise added so that the total variance is background_std^2 * exp(matrix)
            extra_std = self.background_std * torch.sqrt(torch.expm1(self.matrix))
            sinogram[:] = sinogram[:] + self.matrix + torch.randn_like(self.matrix) * extra_std

    def temporal_minimum(self, make_gt, num_rotations, noise_seed):
        """Per-angle minimum over all ground-truth rotations, or None if no arm subtracts it."""
        if not self.subtract_minimum:
            return None
        assert noise_seed is not None, "the rotations are generated twice, so the noise needs a fixed NOISE_SEED"
        minimum = None
        for i in range(num_rotations):
            _, sinogram = make_gt(i, invisible=self.particle_free_minimum)
            minimum = sinogram[:].clone() if minimum is None else torch.minimum(minimum, sinogram[:])
        return minimum

    def remove_background(self, sinogram, minimum, noise_projector):
        """Subtract the temporal minimum and re-estimate the noise. The constant background is added back, because
        around zero the reconstruction's lower limit of 0 biases the residual and no particle would be inserted."""
        if minimum is not None:
            sinogram[:] = sinogram[:] - minimum + self.background_mean
            noise_projector.estimate_noise_from_sides(sinogram)

    def start_rotation(self, ct_sample_recon):
        """Let the reconstruction fit the centre of rotation (mismatch arm)."""
        if self.fit_cor:
            ct_sample_recon.trajectory.centre_of_rotation.requires_grad = True
            ct_sample_recon.trajectory.learning_rate = COR_FIT_LR


@torch.no_grad()
def blur_and_add_signal_noise(sinogram, background_mean, background_std, subset_size):
    """Mismatch arm, in place: Gaussian detector blur, then noise whose variance grows with the particle signal."""
    r = int(np.ceil(3 * BLUR_SIGMA))
    x = torch.arange(-r, r + 1, device=sinogram.device, dtype=torch.float32)
    kernel = torch.exp(-x ** 2 / (2 * BLUR_SIGMA ** 2))
    kernel = kernel / kernel.sum()
    for start in range(0, sinogram.num_projections, subset_size):
        idx = torch.arange(start, min(start + subset_size, sinogram.num_projections), device=sinogram.device)
        img = sinogram[:, idx].permute(1, 0, 2).unsqueeze(1)   # (v, projections, u) -> one (v, u) image per projection
        img = conv2d(pad(img, (r, r, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
        img = conv2d(pad(img, (0, 0, r, r), mode="replicate"), kernel.view(1, 1, -1, 1))
        img = img.squeeze(1).permute(1, 0, 2)
        signal = torch.clamp(img - background_mean, min=0)
        sinogram[:, idx] = img + torch.randn_like(img) * background_std * torch.sqrt(signal / background_mean)


@torch.no_grad()
def project_matrix(solid, sino_params, subset_size, device):
    """Matrix arm: line integrals (v, projections, u) through the solid phase (z, y, x), scaled to MATRIX_P90."""
    vol_shape = tuple(solid.shape)
    pore_mask = PoreMaskPlain(vol_shape, device)
    component = SampleComponent(
        tm.StaticTrack(2, device, vol_shape, learning_rate=0,
                       bounds=[h for dim in range(3) for h in (vol_shape[2 - dim] / 2,) * 2],
                       mask_confines=False, pore_mask=pore_mask, loss_weight=0),
        sm.VolumeArray(3, device, vol_shape, 1, learning_rate=0, attenuation_range=(0, 10), loss_weight=0))
    pore_mask.init_pore_mask([component])
    component.init_component(1)
    component.shape_model.init_close(solid.float(), sigs=0)
    simulation = cs.CTSimulation(device, sino_params, projectors=SequentialCTModule(collections.OrderedDict(
        [('matrix', RayTraceCTSimulation(component, sampling_rate=1))])))
    sinogram = simulation.empty_sinogram(dl.CTDatasetInMemory, device=device)
    sampler = samplers.OrderedSubsetSampler(range(sinogram.num_projections), subset_size=subset_size)
    for _ in range(sampler.num_subsets):
        p = sampler.next_projections().to(sinogram.device)
        sinogram[:, p] = simulation(0 * sinogram[:, p], p)
    line_integrals = sinogram[:].clone()
    inside = line_integrals[line_integrals > 1e-6]
    sample = inside[torch.randperm(len(inside), device=inside.device)[:1_000_000]]   # quantile() has a size limit
    return line_integrals * (MATRIX_P90 / torch.quantile(sample, 0.9))
