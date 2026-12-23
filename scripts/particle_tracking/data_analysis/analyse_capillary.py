"""Capillary experiment: the velocities in the Fig. 1 caption, Table I, Sec. IV A 1 and Fig. 4.

Run this file directly (20 s). It writes numbers.txt and fig4_capillary to PAPER_RESULTS_DIR/analyse_capillary, and
rewrites the published linked_trajectories.csv files from the CTracks frames.
"""
import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [_REPO, os.path.join(_REPO, "src")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # the analysis runs on the CPU

import numpy as np
import tifffile
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scripts.particle_tracking.data_analysis.analysis_functions import ZENODO_DIR, PAPER_RESULTS_DIR, write_lines, \
    save_figure, experiment_dataset, filter_ctracks, load_vectors, spacing_summary, attenuation_by_radius

# ============================================================================
# Settings
# ============================================================================
OUT_DIR = os.path.join(PAPER_RESULTS_DIR, "analyse_capillary")
MASK_FILE = os.path.join(ZENODO_DIR, r"Processed results\Experimental\Capillary\segmentation.tif")
MASK_ROWS, MASK_COLUMNS = slice(0, 800), slice(100, 250)   # part of the mask (z, and x and y) that holds the capillary

VOXEL_UM = 12.2
FRAME_S = 30.0
CAPILLARY_RADIUS = 46.74625    # voxels
NUM_RADIAL_BINS = 20
MAX_FIT_RADIUS = 40.0          # voxels; the bins closer to the wall are left out of the fit

FILTER_PARAMS = dict(min_radius=20, min_atten=30, velocity_clip=10, k_neighbors=5, uod_threshold=2, eps=0.5,
                     isolation_search_radius=15, isolation_min_neighbors=3, isolation_per_frame=False)


def capillary_dataset(rate, num_frames, flow_rate, velocity_maxima):
    """`flow_rate` in nL/min, `velocity_maxima` (x, y, z) of the reconstruction in voxels/frame."""
    return experiment_dataset("Capillary", rate, "capillary", num_frames, flow_rate=flow_rate,
                              filter_params=dict(FILTER_PARAMS, velocity_maxima=velocity_maxima))


DATASETS = {"60nlmin": capillary_dataset("60nlmin", 40, 60, (5, 5, 10)),
            "180nlmin": capillary_dataset("180nlmin", 40, 180, (5, 5, 24)),
            "1ulmin": capillary_dataset("1ulmin", 20, 1000, (5, 5, 120))}
METHODS = {"RDL": ("red", "^"), "CTracks": ("blue", "o")}   # colour and marker in Fig. 4


# ============================================================================
# Velocity profiles
# ============================================================================

def capillary_axis():
    """(x, y) of the capillary axis in every row of the mask."""
    mask = tifffile.imread(MASK_FILE)[MASK_ROWS, MASK_COLUMNS, MASK_COLUMNS] > 0.5
    return np.array([np.argwhere(row).mean(axis=0)[::-1] for row in mask])


def distance_to_axis(table, axis, method):
    """Distance of every vector to the capillary axis. RDL positions are relative to the cropped mask, CTracks
    positions to the full volume."""
    offset = np.array([MASK_COLUMNS.start, MASK_COLUMNS.start, MASK_ROWS.start]) if method == "CTracks" else 0
    x, y, z = (table[["x", "y", "z"]].to_numpy(float) - offset).T
    row = np.clip(np.floor(z).astype(int), 0, len(axis) - 1)
    return np.hypot(x - axis[row, 0], y - axis[row, 1])


def poiseuille(r, centre_velocity):
    return centre_velocity * (1 - (r / CAPILLARY_RADIUS) ** 2)


def binned_profile(distance, speed, edges):
    """Centre, mean velocity and number of vectors of the radial bins that hold vectors."""
    count, _ = np.histogram(distance, edges)
    total, _ = np.histogram(distance, edges, weights=speed)
    filled = count > 0
    return ((edges[:-1] + edges[1:]) / 2)[filled], total[filled] / count[filled], count[filled]


def fit_centre_velocity(r, velocity, count):
    """Centreline velocity of the Poiseuille profile that fits the bins best (least squares weighted by the number of
    vectors). Its relative error equals that of the profile coefficient."""
    k = r <= MAX_FIT_RADIUS
    shape = poiseuille(r[k], 1.0)
    return np.sum(count[k] * shape * velocity[k]) / np.sum(count[k] * shape ** 2)


def cross_section_mean(distance, speed):
    """Mean velocity over the cross-section: the mean per radial bin, weighted by the area of its annulus."""
    edges = np.linspace(0, CAPILLARY_RADIUS, NUM_RADIAL_BINS + 1)
    r, velocity, _ = binned_profile(distance, speed, edges)
    return np.average(velocity, weights=r)   # the area of an annulus of fixed width is proportional to its radius


def profile_figure(profiles, theory):
    """Fig. 4. `profiles` holds (r, velocity, fitted centreline velocity) per flow rate and method, `theory` the expected
    centreline velocity per flow rate."""
    to_um_s = VOXEL_UM / FRAME_S
    r_fit = np.linspace(0, CAPILLARY_RADIUS, 100)
    line = dict(linestyle="--", linewidth=1.5)
    with plt.rc_context({"font.size": 18}):
        fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        for ax, label, rate in zip(axes, ("(a)", "(b)", "(c)"), profiles):
            ax.plot(r_fit, poiseuille(r_fit, theory[rate]), color="black", alpha=0.7, **line)
            for method, (colour, marker) in METHODS.items():
                r, velocity, centre = profiles[rate][method]
                ax.scatter(r, velocity, marker=marker, s=80, color=colour, edgecolors="black", linewidth=1, zorder=10)
                ax.plot(r_fit, poiseuille(r_fit, centre), color=colour, alpha=0.6, **line)
            ax.set_xlim(0, CAPILLARY_RADIUS)
            ax.set_ylim(bottom=0)
            ax.text(0.97, 0.94, label, transform=ax.transAxes, ha="right", va="top", fontweight="bold",
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="white", boxstyle="round,pad=0.4"))
            ax.secondary_yaxis("right", functions=(lambda v: v * to_um_s, lambda v: v / to_um_s))
        axes[0].secondary_xaxis("top", functions=(lambda r: r * VOXEL_UM, lambda r: r / VOXEL_UM))
        handles = [Line2D([], [], color="black", alpha=0.7, label="Poiseuille", **line)]
        handles += [Line2D([], [], color=colour, marker=marker, markersize=9, markeredgecolor="black", label=method, **line)
                    for method, (colour, marker) in METHODS.items()]
        fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.35, 0.39))
        fig.supylabel("Velocity Magnitude (voxels/frame)")
        fig.supxlabel("Radial distance (voxels)")
        size = plt.rcParams["figure.labelsize"]
        fig.text(0.5, 0.98, "Radial distance (\u00b5m)", ha="center", va="top", fontsize=size)
        fig.text(0.98, 0.5, "Velocity Magnitude (\u00b5m/s)", ha="right", va="center", rotation=270, fontsize=size)
        fig.tight_layout(rect=[0, 0, 0.94, 0.94])
        save_figure(fig, OUT_DIR, "fig4_capillary")


def main():
    axis = capillary_axis()
    area_m2 = np.pi * (CAPILLARY_RADIUS * VOXEL_UM * 1e-6) ** 2
    lines = [f"Capillary diameter {2 * CAPILLARY_RADIUS * VOXEL_UM / 1000:.2f} mm"]
    profiles, theory = {}, {}
    for rate, dataset in DATASETS.items():
        filter_ctracks(dataset)
        mean_um_s = dataset["flow_rate"] * 1e-12 / 60 / area_m2 * 1e6
        mean = mean_um_s * FRAME_S / VOXEL_UM
        theory[rate] = 2 * mean
        lines.append(f"{rate}: interstitial velocity {mean_um_s:.2f} um/s, {mean:.1f} voxels/frame; centreline "
                     f"{theory[rate]:.1f} voxels/frame")
        vectors = {method: load_vectors(dataset, method) for method in METHODS}
        distance = {method: distance_to_axis(vectors[method], axis, method) for method in METHODS}
        edges = np.histogram_bin_edges(np.concatenate(list(distance.values())), NUM_RADIAL_BINS)
        profiles[rate] = {}
        for method in METHODS:
            speed = vectors[method].speed.to_numpy()
            r, velocity, count = binned_profile(distance[method], speed, edges)
            centre = fit_centre_velocity(r, velocity, count)
            profiles[rate][method] = r, velocity, centre
            lines.append(f"  {method}: fitted centreline velocity {centre:.1f} voxels/frame; Table I: mean velocity "
                         f"{100 * (cross_section_mean(distance[method], speed) / mean - 1):+.1f}%, profile coefficient "
                         f"{100 * (centre / theory[rate] - 1):+.1f}%")
        ctracks = vectors["CTracks"]
        lines.append(f"  CTracks: {spacing_summary(ctracks)}; "
                     f"{attenuation_by_radius(ctracks.attenuation.to_numpy(), distance['CTracks'])}")
    profile_figure(profiles, theory)
    write_lines(OUT_DIR, "numbers.txt", lines)


if __name__ == "__main__":
    main()
