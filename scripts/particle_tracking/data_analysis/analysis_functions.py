"""Code shared by the analyse_*.py scripts of the paper.

- Paths: DATA_ROOT, ZENODO_DIR (the published records) and PAPER_RESULTS_DIR (numbers and figures).
- Output: `write_lines`, `save_figure`.
- Experimental vectors: `experiment_dataset`, `filter_ctracks`, `load_vectors`, `load_ctrack_files`,
  `spacing_summary`, `attenuation_by_radius`.
- Simulation: `load_gt_rotations`, `load_gt_ids`, `straight_tracks`.
- Matching: `match_tracks_curve` (whole path, used in the paper) and `test_endpoints` (start and end points).
- Recall curve: `logistic_recall`, `fit_recall`.
- Figures: `plot_velocity_distributions`, `plot_abs_velocity_errors`, `plot_angle_err`.
"""
import os

import matplotlib
matplotlib.use("Agg")   # write figures to file only, never open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.optimize import minimize
from scipy.spatial import KDTree

from ctracks.postprocessing.link_and_filter_functions import filter_vectors_direct
from ctrex.utils.filetools import filelist

# Data root - change this if the data drive is moved or mounted under a different drive/path (e.g. on a new PC).
DATA_ROOT = "J:\\"
ZENODO_DIR = os.path.join(DATA_ROOT, r"Data\Published\CTracks paper1 (Zenodo)")       # the published records
PAPER_RESULTS_DIR = os.path.join(DATA_ROOT, r"Processing and tracking\Paper1\results")  # numbers and figures


def first_existing(*paths):
    """The first of `paths` that exists, else the last."""
    return next((p for p in paths if os.path.exists(p)), paths[-1])


# --- Output ------------------------------------------------------------------------------------------------------

def write_lines(folder, name, lines):
    """Print `lines` and write them to folder/name."""
    text = "\n".join(lines)
    print(text)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def save_figure(fig, folder, name):
    """Save `fig` as folder/name.png and .svg and close it."""
    os.makedirs(folder, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


# --- Experimental vectors ----------------------------------------------------------------------------------------

def experiment_dataset(sample, rate, rdl_name, num_frames, **settings):
    """Paths and settings of one flow rate of an experiment in the published record."""
    folder = os.path.join(ZENODO_DIR, r"Processed results\Experimental", sample, rate)
    return dict(num_frames=num_frames,
                ctracks_dir=os.path.join(folder, "ctracks_trajectories"),
                linked_csv=os.path.join(folder, "ctracks_trajectories", "linked_trajectories.csv"),
                rdl_csv=os.path.join(folder, "rdl_results", f"{rdl_name}_{rate}_velocityPoints.csv"),
                mask_file=os.path.join(folder, "util_recons", "registered_mask.tif"), **settings)


def load_raw_ctracks(dataset):
    """CTracks vectors before post-processing, as the input of `filter_vectors_direct`: positions, velocities and
    (radius, attenuation), each with one array per frame."""
    files = filelist(dataset["ctracks_dir"], fmt="scan_%s.npy", sort=True)[:dataset["num_frames"]]
    pos, vel, _, _, _, shape = load_ctrack_files(files)
    return pos, vel, shape


def filter_ctracks(dataset):
    """Post-process the CTracks vectors with the dataset's `filter_params` and write linked_trajectories.csv."""
    filtered, _ = filter_vectors_direct(*load_raw_ctracks(dataset), **dataset["filter_params"])
    filtered.to_csv(dataset["linked_csv"], index=False)


def load_vectors(dataset, method):
    """Table of the post-processed vectors of "CTracks" or "RDL", with the columns frame, x, y, z, vx, vy, vz and the
    velocity magnitude, speed."""
    if method == "CTracks":
        table = pd.read_csv(dataset["linked_csv"])
    else:
        table = pd.read_csv(dataset["rdl_csv"]).iloc[1:]   # the first row is a placeholder of zeros
    table = table[table.frame < dataset["num_frames"]].copy()
    table["speed"] = np.linalg.norm(table[["vx", "vy", "vz"]], axis=1)
    return table


def spacing_summary(table):
    """Particles per frame and the median distance to the nearest particle."""
    frames = [frame[["x", "y", "z"]].to_numpy(float) for _, frame in table.groupby("frame")]
    nearest = np.concatenate([KDTree(p).query(p, k=2)[0][:, 1] for p in frames])
    return (f"{np.median([len(p) for p in frames]):.0f} particles per frame (median), nearest-neighbour distance "
            f"{np.median(nearest):.1f} voxels")


def attenuation_by_radius(attenuation, radial_distance):
    """Median fitted attenuation (per detector pixel) of the third of the particles closest to the sample axis and of the
    third furthest from it. The stored values are 10x larger."""
    inner, outer = np.quantile(radial_distance, [1 / 3, 2 / 3])
    centre = np.median(attenuation[radial_distance <= inner]) / 10
    edge = np.median(attenuation[radial_distance >= outer]) / 10
    return f"median attenuation near the axis {centre:.5f}, near the edge {edge:.5f} ({100 * (edge / centre - 1):+.0f}%)"


def load_ctrack_files(files, crop_transform = np.zeros(3)):
    """Load per-frame CTrack reconstruction `.npy` files into positions, velocities, radii, and attenuations.

    Each file is a pickled dict with key 'reconstruction' = (control_points[N,2,3], (radii[N], attenuations[N])).
    Per particle, the two control points are reduced to one position (their mean, optionally shifted by
    `crop_transform`) and one velocity (endpoint difference: end - start).

    Returns:
        ctrack_pos: list of per-frame position arrays.
        ctrack_vel: list of per-frame velocity arrays.
        ctrack_pos_all: all positions concatenated across frames.
        ctrack_vel_all: all velocities concatenated across frames.
        ctrack_vel_all_magnitude: magnitude of `ctrack_vel_all`.
        (ctrack_radius, ctrack_att): lists of per-frame radius and attenuation arrays.
    """
    ctrack_pos, ctrack_vel = [], []
    ctrack_radius, ctrack_att = [], []
    for file in files:
        ctrack_results = np.load(file, allow_pickle=True).item()
        ctrack_recon = ctrack_results['reconstruction'][0]  # Y,2,3
        ctrack_recon -= crop_transform
        ctrack_pos.append(ctrack_recon.mean(axis=1))
        ctrack_vel.append(ctrack_recon[:, -1, :] - ctrack_recon[:, 0, :])

        rad, att = ctrack_results['reconstruction'][1]
        ctrack_radius.append(rad)
        ctrack_att.append(att)
    ctrack_pos_all = np.concatenate(ctrack_pos, axis=0)
    ctrack_vel_all = np.concatenate(ctrack_vel, axis=0)

    ctrack_vel_all_magnitude = np.linalg.norm(ctrack_vel_all, axis=1)
    return ctrack_pos, ctrack_vel, ctrack_pos_all, ctrack_vel_all, ctrack_vel_all_magnitude, (ctrack_radius, ctrack_att)


# --- Simulation --------------------------------------------------------------------------------------------------

def load_gt_rotations(npz_file, rotations):
    """True positions per rotation, (N, 851, 3) at the projection times (ground_truth_rotations.npz)."""
    with np.load(npz_file) as z:
        return [z[f"rot{i}"] for i in rotations]


def load_gt_ids(npz_file, rotations):
    """Particle ids per rotation, in the order of `load_gt_rotations`."""
    with np.load(npz_file) as z:
        return [z[f"ids{i}"] for i in rotations]


def straight_tracks(start, end, num_times):
    """(N, num_times, 3) positions on the straight lines from `start` to `end`, both (N, 3)."""
    t = np.linspace(0.0, 1.0, num_times)[None, :, None]
    return start[:, None] + t * (end - start)[:, None]


# --- Matching ----------------------------------------------------------------------------------------------------

def match_tracks_curve(gt_tracks, recon_tracks, tolerance=1.73, num_samples=12, min_coverage=0.7, max_factor=4.0):
    """One-to-one matching over the whole path (Sec. III B).

    Both track sets are (N, T, 3) with the same T times and are compared at `num_samples` equally spaced times. A pair
    can match when at least `min_coverage` of these points are within `tolerance` and none is further than
    `max_factor * tolerance`. Pairs are accepted in order of decreasing coverage, then increasing largest distance.

    Returns (matched_gt_indices, matched_recon_indices)."""
    idx = np.linspace(0, gt_tracks.shape[1] - 1, num_samples).astype(int)
    g, r = gt_tracks[:, idx], recon_tracks[:, idx]
    # the mean positions of a matching pair are closer than this, so all other pairs can be skipped
    nearby = KDTree(r.mean(axis=1)).query_ball_point(g.mean(axis=1), r=6 * tolerance)
    pairs = []
    for gi, candidates in enumerate(nearby):
        for ri in candidates:
            distance = np.linalg.norm(g[gi] - r[ri], axis=-1)
            coverage = np.mean(distance <= tolerance)
            if coverage >= min_coverage and distance.max() <= max_factor * tolerance:
                pairs.append((-coverage, distance.max(), gi, ri))
    matched = {}   # reconstructed index of each matched true index
    used = set()
    for _, _, gi, ri in sorted(pairs, key=lambda p: p[:2]):
        if gi not in matched and ri not in used:
            matched[gi] = ri
            used.add(ri)
    return np.array(list(matched), dtype=np.intp), np.array(list(matched.values()), dtype=np.intp)


def test_endpoints(gt_tracks, recon_tracks, min_truth_distance = 1.73):
    """Greedily match ground-truth and reconstructed tracks by summed start/end-point distance.

    Computes pairwise distances between each ground-truth and reconstructed track's start and
    end points, then greedily assigns matches from closest to farthest pair (one-to-one), stopping
    once the summed distance exceeds `2 * min_truth_distance`.

    Returns:
        ((num_true_particles, num_gt, num_recon),
         (matched_gt_points, gt_unmatched_points, recon_unmatched_points),
         (matched_gt_indices, matched_recon_indices))
    """
    num_gt = gt_tracks.shape[0]
    num_recon = recon_tracks.shape[0]

    # Extract only the start (0) and end (-1) points
    # gt_start_end: (num_gt, 2, 3)
    gt_start_end = gt_tracks[:, [0, -1], :]
    # recon_start_end: (num_recon, 2, 3)
    recon_start_end = recon_tracks[:, [0, -1], :]

    # --- 1. Pairwise Distance Calculation ---

    # Expand for pairwise distance computation:
    # (N_gt, 1, 2, 3) vs (1, N_recon, 2, 3)
    # Using np.newaxis is equivalent to torch.unsqueeze
    gt_exp = gt_start_end[:, np.newaxis, :, :]
    recon_exp = recon_start_end[np.newaxis, :, :, :]

    # diffs: (num_gt, num_recon, 2, 3)
    diffs = gt_exp - recon_exp

    # dists: (num_gt, num_recon, 2)
    # np.linalg.norm(..., axis=-1) is equivalent to torch.norm(..., dim=-1)
    dists = np.linalg.norm(diffs, axis=-1)

    # Sum of distances for start point and end point
    # total_dists: (num_gt, num_recon)
    total_dists = dists.sum(axis=-1)

    # --- 2. Sorting and Index Mapping ---

    # Flatten all distances and sort the flattened indices (equivalent to torch.sort)
    # all_pairs: (num_gt * num_recon,)
    all_pairs = total_dists.flatten()

    # sorted_indices contains the flattened indices that would sort the array
    sorted_indices = np.argsort(all_pairs)
    # sorted_dists: The actual sorted distances
    sorted_dists = all_pairs[sorted_indices]

    # Map the flattened index back to (gt_idx, recon_idx)
    # Using np.divmod or // and %
    gt_indices = sorted_indices // num_recon
    recon_indices = sorted_indices % num_recon

    # --- 3. Exclusive Matching and Index Collection ---

    # Boolean masks for marking tracks as already matched (one-to-one mapping)
    # Use np.bool_ or bool for boolean dtype
    matched_gt = np.zeros(num_gt, dtype=bool)
    matched_recon = np.zeros(num_recon, dtype=bool)

    matched_gt_indices= []
    matched_recon_indices = []
    num_true_particles = 0

    # Iterate through the pairs from closest distance to farthest
    # Use standard iteration over NumPy arrays
    for gt_idx, recon_idx, dist in zip(gt_indices, recon_indices, sorted_dists):

        # Distance threshold check
        # This is equivalent to the original torch.Tensor.item() logic
        # as NumPy indices and values are already standard Python types.
        if dist > 2 * min_truth_distance:
            break  # Optimization: No need to check further — too far

        # Exclusive match check (Hungarian-like)
        if not matched_gt[gt_idx] and not matched_recon[recon_idx]:
            # Lock the pair
            matched_gt[gt_idx] = True
            matched_recon[recon_idx] = True
            num_true_particles += 1

            # Store the indices of the successfully locked pair
            matched_gt_indices.append(gt_idx)
            matched_recon_indices.append(recon_idx)

    # --- 4. Slicing to Achieve Parallelism ---

    # Convert index lists to NumPy arrays for efficient slicing
    # Use np.intp (or np.int64) for indexing
    matched_gt_np_indices = np.array(matched_gt_indices, dtype=np.intp)
    matched_recon_np_indices = np.array(matched_recon_indices, dtype=np.intp)

    # Use the ALIGNED index arrays to slice the start/end points.
    matched_gt_points = gt_start_end[matched_gt_np_indices]
    matched_recon_points = recon_start_end[matched_recon_np_indices]

    # Calculate unmatched points using the boolean masks (boolean indexing)
    gt_unmatched_points = gt_start_end[~matched_gt]
    recon_unmatched_points = recon_start_end[~matched_recon]

    # --- 5. Return Results in Requested Format ---

    return (num_true_particles, num_gt, num_recon), \
        (matched_gt_points, gt_unmatched_points, recon_unmatched_points), \
        (matched_gt_np_indices, matched_recon_np_indices)


# --- Recall curve ------------------------------------------------------------------------------------------------

def logistic_recall(v, r0, v50, w):
    """Recall r0 / (1 + exp((v - v50) / w)): upper asymptote r0, midpoint v50 (recall r0 / 2) and width w."""
    return r0 / (1 + np.exp(np.clip((v - v50) / w, -50, 50)))


def fit_recall(v, n_true, n_found, model=logistic_recall, asymptote=None, least_squares=False):
    """Fit a recall curve to the counts per velocity bin and return its (r0, v50, w).

    The fit maximises the binomial likelihood, or minimises the variance-weighted squared residuals with
    `least_squares`. `asymptote` fixes r0."""
    recall = n_found / n_true
    variance = (n_found + 0.5) * (n_true - n_found + 0.5) / (n_true + 1) ** 3

    def curve(p):   # p = (logit of r0, v50, log of w), so that 0 < r0 < 1 and w > 0
        return asymptote or 1 / (1 + np.exp(-p[0])), p[1], np.exp(p[2])

    def loss(p):
        q = np.clip(model(v, *curve(p)), 1e-9, 1 - 1e-9)
        if least_squares:
            return ((recall - q) ** 2 / variance).sum()
        return -(n_found * np.log(q) + (n_true - n_found) * np.log(1 - q)).sum()

    r_start = np.clip(np.median(recall[:5]), 0.05, 0.95)
    fits = [minimize(loss, [np.log(r_start / (1 - r_start)), v50_start, np.log(3.0)], method="Nelder-Mead",
                     options=dict(maxiter=6000, xatol=1e-4, fatol=1e-7)) for v50_start in (3, 5, 10, 20, 30)]
    return curve(min(fits, key=lambda f: f.fun).x)


# --- Figures -----------------------------------------------------------------------------------------------------

def plot_velocity_distributions(ctracks_vel, rdl_vel, num_bins=20):
    """Distributions of the velocity components and the velocity magnitude of both methods, with the means as dashed
    lines. Returns the figure."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    columns = [lambda v, i=i: v[:, i] for i in range(3)] + [lambda v: np.linalg.norm(v, axis=1)]
    for ax, name, column in zip(axes.flat, ("v_x", "v_y", "v_z", r"|\mathbf{v}|"), columns):
        ctracks, rdl = column(ctracks_vel), column(rdl_vel)
        bins = np.linspace(min(ctracks.min(), rdl.min()), max(ctracks.max(), rdl.max()), num_bins)
        for values, colour in ((ctracks, 'b'), (rdl, 'r')):
            ax.hist(values, bins=bins, color=colour, linewidth=2, histtype='step', density=True)
            ax.axvline(values.mean(), color=colour, linestyle='--', label=f"Mean: {values.mean():.2f}")
        ax.set(xlabel=f"${name}$ (voxels/frame)", ylabel="Probability Density")
        ax.legend(loc='upper right')
    fig.legend([Line2D([], [], color='b', lw=2), Line2D([], [], color='r', lw=2)], ['CTracks', 'RDL'],
               loc='upper right', ncol=2, fontsize=18, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def _binned_median_step_line(ax, x, y, num_bins=50, bin_edges=None, c='b', label="", min_count=5):
    """Draw the median of `y` per bin of `x` as a step line and return the bin edges, which a second call can reuse.
    The line stops at the first bin with fewer than `min_count` points."""
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    count, bin_edges = np.histogram(x, bins=num_bins if bin_edges is None else bin_edges)
    idx = np.clip(np.digitize(x, bin_edges) - 1, 0, len(count) - 1)
    median = np.array([np.median(y[idx == i]) if n >= min_count else np.nan for i, n in enumerate(count)])
    median[np.cumsum(count < min_count) > 0] = np.nan
    ax.stairs(median, bin_edges, linewidth=2, color=c, label=label, baseline=None)
    return bin_edges


RELATIVE_ERRORS_PCT = [2.5, 5.0, 7.5, 10, 12.5, 15, 20]   # guide lines of `plot_abs_velocity_errors`


def plot_abs_velocity_errors(ctracks_speeds, rdl_speeds):
    """Median absolute velocity error against the true velocity magnitude, with lines of constant relative error.
    Each argument is a (true, reconstructed) pair of velocity magnitudes. Returns the figure."""
    plt.rcParams.update({'font.size': 18})
    fig, ax = plt.subplots(figsize=(10, 6))
    bin_edges = _binned_median_step_line(ax, ctracks_speeds[0], np.abs(ctracks_speeds[1] - ctracks_speeds[0]),
                                         c='blue', label="CTracks")
    _binned_median_step_line(ax, rdl_speeds[0], np.abs(rdl_speeds[1] - rdl_speeds[0]), bin_edges=bin_edges,
                             c='red', label="RDL")
    ax.set(xlabel="Velocity magnitude (voxels/frame)", ylabel="Velocity error (voxels/frame)")

    ax.set_xlim(0, 1.12 * ax.get_xlim()[1])   # room for the percentage labels beyond the end of the curves
    ax.set_ylim(bottom=0)
    xmax, ymax = ax.get_xlim()[1], ax.get_ylim()[1]
    for i, pct in enumerate(RELATIVE_ERRORS_PCT):
        slope = pct / 100
        x_end = min(xmax, ymax / slope)   # end the line at the edge of the axes
        ax.plot([0, x_end], [0, slope * x_end], 'k:', alpha=0.6, label='Relative error' if i == 0 else None)
        ax.text(0.92 * x_end, 0.92 * x_end * slope, f"{pct}%", color='black', alpha=0.9, ha='center', va='center',
                fontsize=14, bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=2))
    ax.legend(loc='upper left', framealpha=0.9, frameon=True, fontsize=14)
    fig.tight_layout()
    return fig


def angle_between(v1, v2):
    """Angle in degrees between the rows of two (N, 3) velocity arrays."""
    with np.errstate(divide='ignore', invalid='ignore'):
        cos = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0)))


def plot_angle_err(ctracks_velocities, rdl_velocities, tolerance=1.73):
    """Median angular error (degrees) against the true velocity magnitude, with the largest angle that can still match.
    Each argument is a (true, reconstructed) pair of (N, 3) velocities. Returns the figure.

    `match_tracks_curve` needs 9 of the 12 points within the tolerance. These span at least 8/11 of the rotation, so the
    velocities of two matching straight tracks differ by at most 2 * tolerance / (8/11)."""
    plt.rcParams.update({'font.size': 18})
    fig, ax = plt.subplots(figsize=(10, 6))
    bin_edges = None
    for (v_true, v_recon), colour, label in ((ctracks_velocities, 'blue', "CTracks"), (rdl_velocities, 'red', "RDL")):
        bin_edges = _binned_median_step_line(ax, np.linalg.norm(v_true, axis=1), angle_between(v_true, v_recon),
                                             bin_edges=bin_edges, c=colour, label=label)
    largest_difference = 2 * tolerance * 11 / 8
    speed = np.linspace(largest_difference, ax.get_xlim()[1], 300)
    ax.plot(speed, np.rad2deg(np.arcsin(largest_difference / speed)), 'k:', label="Max. match angle")
    ax.set(xlabel="Velocity magnitude (voxels/frame)", ylabel="Angular error (°)", yscale='log')
    ax.set_yticks([2, 5, 10, 20, 50, 90], ["2", "5", "10", "20", "50", "90"])
    ax.minorticks_off()
    ax.set_xlim(0, speed[-1])
    ax.legend(loc='upper right', framealpha=0.7, frameon=True)
    fig.tight_layout()
    return fig
