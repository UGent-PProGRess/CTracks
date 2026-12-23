"""Porous-glass experiment: Table II, Sec. IV A 2 and Figs 6 and 7, with SI S1 and S5-S8 (Figs S2, Tables S3 and S4).

Run this file directly; RUN_STEPS selects the steps, each of which writes <step>.txt to
PAPER_RESULTS_DIR/analyse_porous:
    numbers    post-processing, Table II, comparison with the CFD (Table S4), particle spacing, fluid properties (SI S1)
               and Fig. 6 (1 min). Rewrites the published linked_trajectories.csv files, which the other steps read.
    masks      Table II with a dilated and an eroded pore mask (SI S1), and the mean pore size (1 min)
    filters    sensitivity to the post-processing thresholds (SI S5, Table S3) (6 min)
    tail       estimate of the 1 uL/min velocity distribution from the 180 nL/min one (SI S6, Fig. S2) (10 s)
    fields     interpolated velocity fields against the CFD (SI S8, Fig. 7). Needs the ptv_interpolation package (40 min)

Two voxel grids are used. The CTracks positions are on the full volume, whose central part (CROP) is the grid of the CFD.
The RDL positions and the registered masks are on the grid of the dynamic scans, a few voxels off (`rdl_offset`).
"""
import itertools
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [_REPO, os.path.join(_REPO, "src")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # the analysis runs on the CPU

import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, map_coordinates, zoom
from skimage.morphology import skeletonize

from ctracks.postprocessing.link_and_filter_functions import filter_vectors_direct
from scripts.particle_tracking.data_analysis.analysis_functions import ZENODO_DIR, PAPER_RESULTS_DIR, \
    write_lines, save_figure, experiment_dataset, load_raw_ctracks, filter_ctracks, load_vectors, spacing_summary, \
    attenuation_by_radius, logistic_recall, plot_velocity_distributions

# ============================================================================
# Settings
# ============================================================================
RUN_STEPS = [   # comment out the steps that should not run
    "numbers",   # Table II, Table S4, Fig. 6, fluid properties (1 min)
    "masks",     # pore-mask sensitivity, mean pore size (10 s)
    "filters",   # Table S3 (6 min)
    "tail",      # 1 uL/min tail, Fig. S2 (1 s)
    #"fields",    # Fig. 7, correlation of the interpolated fields (40 min)
]

# --- Data ---
OUT_DIR = os.path.join(PAPER_RESULTS_DIR, "analyse_porous")
PORE_MASK = os.path.join(ZENODO_DIR, r"Processed results\Experimental\Porous glass\segmentation.tif")
PORE_MASK_CROPPED = os.path.join(ZENODO_DIR, r"Processed results\Experimental\Porous glass\segmentation_cropped.tif")
CFD_DIR = os.path.join(ZENODO_DIR, r"Raw data\Simulation\fields")
# tracks of the tracer settling in silicone oil without flow
SETTLING_CSV = os.path.join(ZENODO_DIR, r"Processed results\Experimental\Porous glass\tracer_settling\tracks_pore_snr6.csv")
PTV_INTERPOLATION_DIR = r"C:\Users\rvdrmerw\Code\PycharmProjects\ptv_interpolation"

# --- Acquisition ---
VOXEL_UM = 12.2
FRAME_S = 850 * 35.25e-3                                # projections per rotation x exposure time
ROWS, COLUMNS = slice(224, 724), slice(80, 480)         # analysed part of the volume (z, and x and y)
CROP_ORIGIN = np.array([80, 80, 224])                   # its first voxel (x, y, z)
BULTREYS_2022_VELOCITY = 0.62                           # interstitial velocity of Bultreys et al. (2022), voxels/frame


def porous_dataset(rate, num_frames, flow_rate, **filter_params):
    """`flow_rate` in nL/min; `filter_params` are the post-processing thresholds (Table S2)."""
    return experiment_dataset("Porous glass", rate, "visco_sample2", num_frames, flow_rate=flow_rate,
                              filter_params=dict(filter_params, eps=0.5))


DATASETS = {
    "60nlmin": porous_dataset(
        "60nlmin", 90, 60, velocity_maxima=(7.5, 7.5, 10), min_radius=20, min_atten=30, velocity_clip=10, k_neighbors=5,
        uod_threshold=1.5, isolation_search_radius=10, isolation_min_neighbors=5, isolation_per_frame=False),
    "180nlmin": porous_dataset(
        "180nlmin", 60, 180, velocity_maxima=(7.5, 7.5, 15), min_radius=20, min_atten=30, velocity_clip=5, k_neighbors=10,
        uod_threshold=3, isolation_search_radius=30, isolation_min_neighbors=1, isolation_per_frame=True),
    "1ulmin": porous_dataset(
        "1ulmin", 20, 1000, velocity_maxima=(25, 25, 50), min_radius=0, min_atten=20, velocity_clip=10, k_neighbors=5,
        uod_threshold=3, isolation_search_radius=15, isolation_min_neighbors=10, isolation_per_frame=False),
}
METHODS = ("RDL", "CTracks")

# --- filters step ---
COMMON_THRESHOLDS = dict(min_radius=20, min_atten=30, velocity_clip=10, k_neighbors=5, uod_threshold=3, eps=0.5,
                         isolation_search_radius=15, isolation_min_neighbors=5, isolation_per_frame=False)
VARIED_THRESHOLDS = ["min_radius", "min_atten", "velocity_clip", "k_neighbors", "uod_threshold", "eps",
                     "isolation_search_radius", "isolation_min_neighbors"]
SEARCH_1ULMIN = dict(min_atten=[0, 10, 20, 30], min_radius=[0, 20], velocity_clip=[5, 10, 20], uod_threshold=[2, 3, 5],
                     k_neighbors=[5, 10], isolation_search_radius=[15, 30], isolation_min_neighbors=[1, 3, 5, 10])

# --- tail step ---
SIMULATED_V50, SIMULATED_WIDTH = 22.08, 4.43   # CTracks recall fit of Fig. 9 (analyse_simulation.py)
SLOW_LIMIT = 5.0                               # voxels/frame; slower vectors are in excess at 1 uL/min
MATCHED_VELOCITIES = (5.0, 12.0)               # where the expected and measured counts are matched, voxels/frame

# --- fields step: interpolation settings of the paper, and those of the sensitivity test ---
REGULARISATION, WALL_SPACING = 200, 50
REGULARISATIONS, WALL_SPACINGS = (50, 200, 800), (25, 50, 100)
PARALLEL_INTERPOLATIONS = 4                    # each needs up to about 20 GB of memory
FIG7_RATE = "180nlmin"
FIG7_VELOCITY_RANGE = (1, 6)

# --- Fluid (SI S1). Densities in g/cm3, viscosities in Pa s ---
RELAXATION_TIME_S = 2.0
THROAT_RADIUS_UM = 61.0
TRACER_DENSITY, TRACER_DIAMETER_UM = 1.40, 22.0
SILICONE_OIL = (1.05, 0.20)
GLYCEROL = {("capillary", "20 C"): (1.2475, 0.523), ("capillary", "25 C"): (1.2445, 0.365),        # 95 wt%
            ("porous glass", "20 C"): (1.2213, 0.109), ("porous glass", "25 C"): (1.2183, 0.081)}  # 85 wt%


# ============================================================================
# Interstitial velocity and comparison with the CFD
# ============================================================================

def interstitial_velocity(rate, pore_area_voxels):
    """Q / (phi A) in voxels/frame. phi A is the mean pore area of the analysed rows, given in voxels."""
    flow_m3_s = DATASETS[rate]["flow_rate"] * 1e-12 / 60
    return flow_m3_s / (pore_area_voxels * (VOXEL_UM * 1e-6) ** 2) * FRAME_S / (VOXEL_UM * 1e-6)


def interstitial_velocities():
    """Interstitial velocity per flow rate, with the pore mask of the reconstructions and the CFD."""
    area = (tifffile.imread(PORE_MASK)[ROWS] > 0).sum(axis=(1, 2)).mean()
    return {rate: interstitial_velocity(rate, area) for rate in DATASETS}


def flow_direction_error(table, interstitial):
    """Error of the mean flow-direction velocity (along -z) relative to the interstitial velocity, in %."""
    return 100 * (-table.vz.mean() / interstitial - 1)


def rdl_offset(rate, search=10):
    """Shift (x, y, z) from the grid of the dynamic scans to that of the CFD, from the peak of the cross-correlation of
    the pore masks on both grids."""
    moving = (tifffile.imread(DATASETS[rate]["mask_file"])[ROWS, COLUMNS, COLUMNS] > 127).astype(np.float32)
    reference = tifffile.imread(PORE_MASK_CROPPED).astype(np.float32)
    spectrum = np.fft.rfftn(reference - reference.mean()) * np.conj(np.fft.rfftn(moving - moving.mean()))
    correlation = np.fft.irfftn(spectrum, s=reference.shape, axes=(0, 1, 2))
    shifts = np.arange(-search, search + 1)
    window = correlation[np.ix_(shifts, shifts, shifts)]
    return shifts[list(np.unravel_index(window.argmax(), window.shape))][::-1]


def load_cfd():
    """CFD velocity (vx, vy, vz) and fluid mask."""
    velocity = [tifffile.imread(os.path.join(CFD_DIR, f"U{c}.tif")).astype(np.float32) for c in "xyz"]
    return velocity, tifffile.imread(os.path.join(CFD_DIR, "mask.tif")) > 0


def compare_with_cfd(table, offset, interstitial, cfd):
    """Velocity magnitudes against the CFD at the same positions (Table S4). `offset` (x, y, z) moves the positions to
    the CFD grid. The CFD is scaled so that its mean flow-direction velocity equals the interstitial velocity, and only
    particles inside its fluid are used."""
    velocity, fluid = cfd
    zyx = (table[["x", "y", "z"]].to_numpy(float) + offset)[:, ::-1]
    inside = np.all((zyx >= 0) & (zyx <= np.array(fluid.shape) - 1), axis=1)
    inside[inside] = fluid[tuple(np.round(zyx[inside]).astype(int).T)]
    scale = interstitial / abs(velocity[2][fluid].mean())
    expected = scale * np.linalg.norm([map_coordinates(v, zyx[inside].T, order=1, mode="nearest") for v in velocity], axis=0)
    measured = table.speed.to_numpy()[inside]
    error = measured - expected
    return dict(particles=len(expected), CFD_mean=expected.mean(), NMAE=np.abs(error).mean() / expected.mean(),
                NRMSE=np.sqrt((error ** 2).mean()) / expected.mean(), R=np.corrcoef(measured, expected)[0, 1],
                R2=1 - (error ** 2).sum() / ((expected - expected.mean()) ** 2).sum())


# ============================================================================
# numbers
# ============================================================================

def slow_particle_numbers(rate, rdl, ctracks):
    """Vectors slower than 0.5 voxels/frame (Fig. 6 caption, Sec. IV A 2), and how long and how far the RDL tracks with a
    median velocity below 0.5 voxels/frame are followed."""
    raw = np.linalg.norm(np.concatenate(load_raw_ctracks(DATASETS[rate])[1]), axis=1)
    tracks = rdl.sort_values("frame").groupby("particle")
    slow = tracks.speed.median() < 0.5
    frames = tracks.frame.max() - tracks.frame.min() + 1
    distance = np.linalg.norm(tracks[["x", "y", "z"]].last() - tracks[["x", "y", "z"]].first(), axis=1)
    return (f"  slower than 0.5 voxels/frame: {100 * (ctracks.speed < 0.5).mean():.1f}% of the CTracks vectors "
            f"({100 * (raw < 0.5).mean():.1f}% before post-processing) and {100 * slow.mean():.0f}% of the RDL tracks, which "
            f"are followed for {frames[slow].median():.0f} frames and move {np.median(distance[slow]):.1f} voxels (medians)")


def fluid_numbers(interstitial):
    """Settling velocity of the tracer, scaled from silicone oil to the glycerol solutions with Stokes' law, and the
    Weissenberg and Stokes numbers (SI S1)."""
    oil_density, oil_viscosity = SILICONE_OIL
    in_oil = abs(pd.read_csv(SETTLING_CSV)["vz"].median())   # um/s
    lines = []
    for (sample, temperature), (density, viscosity) in GLYCEROL.items():
        settling = in_oil * (TRACER_DENSITY - density) / (TRACER_DENSITY - oil_density) * oil_viscosity / viscosity
        lines.append(f"Settling velocity in the {sample} fluid at {temperature}: {settling:.2f} um/s")
    velocity = {rate: u * VOXEL_UM / FRAME_S for rate, u in interstitial.items()}   # um/s
    lines.append("Interstitial velocity: " + ", ".join(f"{rate} {u:.2f} um/s" for rate, u in velocity.items()))
    lines.append("Weissenberg number: " + ", ".join(f"{rate} {RELAXATION_TIME_S * u / THROAT_RADIUS_UM:.2f}"
                                                   for rate, u in velocity.items()))
    viscosity = GLYCEROL["porous glass", "20 C"][1]
    stokes = TRACER_DENSITY * 1e3 * (TRACER_DIAMETER_UM * 1e-6) ** 2 * velocity["1ulmin"] / (18 * viscosity * THROAT_RADIUS_UM)
    return lines + [f"Stokes number at 1 uL/min: {stokes:.1e}"]


def numbers():
    interstitial, cfd = interstitial_velocities(), load_cfd()
    lines, comparison = ["Table II, with the particle spacing"], []
    for rate, dataset in DATASETS.items():
        filter_ctracks(dataset)
        vectors = {method: load_vectors(dataset, method) for method in METHODS}
        u, ctracks = interstitial[rate], vectors["CTracks"]
        offsets = {"RDL": rdl_offset(rate), "CTracks": -CROP_ORIGIN}
        comparison += [dict(rate=rate, method=m, **compare_with_cfd(vectors[m], offsets[m], u, cfd)) for m in METHODS]
        axis = CROP_ORIGIN[:2] + (COLUMNS.stop - COLUMNS.start) / 2
        distance = np.linalg.norm(ctracks[["x", "y"]].to_numpy() - axis, axis=1)
        lines += [f"{rate}: interstitial velocity {u:.2f} voxels/frame, {u / BULTREYS_2022_VELOCITY:.1f}x Bultreys et al. "
                  "(2022); error " + ", ".join(f"{m} {flow_direction_error(vectors[m], u):+.1f}%" for m in METHODS),
                  f"  CTracks: {spacing_summary(ctracks)}; "
                  f"{attenuation_by_radius(ctracks.attenuation.to_numpy(), distance)}",
                  slow_particle_numbers(rate, vectors["RDL"], ctracks)]
        if rate == "180nlmin":
            with plt.rc_context({"font.size": 18}):
                save_figure(plot_velocity_distributions(*(vectors[m][["vx", "vy", "vz"]].to_numpy()
                                                          for m in ("CTracks", "RDL"))), OUT_DIR, "fig6_velocity_distributions")
    lines += ["Table S4", pd.DataFrame(comparison).to_string(index=False, float_format="{:.2f}".format)]
    write_lines(OUT_DIR, "numbers.txt", lines + fluid_numbers(interstitial))


# ============================================================================
# masks
# ============================================================================

def pore_size_um():
    """Median diameter of the pore space on its skeleton, in the central square of the CFD mask."""
    fluid = tifffile.imread(os.path.join(CFD_DIR, "mask.tif")) > 0
    footprint = fluid.any(axis=0)
    y, x = np.round(np.argwhere(footprint).mean(axis=0)).astype(int)
    half = int(0.9 * np.sqrt(footprint.sum() / np.pi) / np.sqrt(2))   # 90% of the square inside the round sample
    fluid = fluid[:, y - half:y + half, x - half:x + half]
    return 2 * np.median(distance_transform_edt(fluid)[skeletonize(fluid) > 0]) * VOXEL_UM


def masks():
    used = tifffile.imread(PORE_MASK)[ROWS.start - 1:ROWS.stop + 1] > 0   # one row extra on either side
    footprint = used.any(axis=0)
    variants = {"used": used, "dilated by one voxel": binary_dilation(used) & footprint,
                "eroded by one voxel": binary_erosion(used)}
    area = {name: mask[1:-1].sum(axis=(1, 2)).mean() for name, mask in variants.items()}
    lines = []
    for rate, dataset in DATASETS.items():
        vectors = {method: load_vectors(dataset, method) for method in METHODS}
        for name in variants:
            u = interstitial_velocity(rate, area[name])
            lines.append(f"{rate}, mask {name}: porosity {area[name] / footprint.sum():.2f}, interstitial velocity {u:.2f} "
                         f"voxels/frame ({100 * (area['used'] / area[name] - 1):+.0f}%); error " +
                         ", ".join(f"{m} {flow_direction_error(vectors[m], u):+.1f}%" for m in METHODS))
    size = pore_size_um()
    write_lines(OUT_DIR, "masks.txt", lines + [f"Mean pore size {size:.0f} um ({size / VOXEL_UM:.1f} voxels)"])


# ============================================================================
# filters
# ============================================================================

def filters():
    """Table S3: common thresholds for all flow rates, every threshold changed by +-50% one at a time, and a search over
    combinations of thresholds at 1 uL/min."""
    interstitial, cfd = interstitial_velocities(), load_cfd()

    def apply(raw, rate, thresholds):
        table, _ = filter_vectors_direct(*raw, **thresholds)
        table["speed"] = np.linalg.norm(table[["vx", "vy", "vz"]], axis=1)
        return dict(vectors=len(table), error=flow_direction_error(table, interstitial[rate]),
                    R=compare_with_cfd(table, -CROP_ORIGIN, interstitial[rate], cfd)["R"])

    lines = ["Error of the mean flow-direction velocity (%) and correlation with the CFD"]
    for rate, dataset in DATASETS.items():
        tuned, raw = dataset["filter_params"], load_raw_ctracks(dataset)
        variants = {"tuned": tuned, "common set": dict(tuned, **COMMON_THRESHOLDS)}
        for name in VARIED_THRESHOLDS:
            for factor in (0.5, 1.5):
                value = tuned[name] * factor
                if isinstance(tuned[name], int):
                    value = max(1, round(value))
                if tuned[name] and value != tuned[name]:   # a threshold of 0 or 1 cannot be halved
                    variants[f"{name} {tuned[name]} -> {value}"] = dict(tuned, **{name: value})
        table = pd.DataFrame({name: apply(raw, rate, thresholds) for name, thresholds in variants.items()}).T
        changed = table.iloc[2:]
        lines += [rate, table.to_string(formatters=dict(vectors="{:.0f}".format, error="{:+.1f}".format, R="{:.2f}".format)),
                  f"  thresholds +-50%: error {changed.error.min():+.1f} to {changed.error.max():+.1f}%, "
                  f"R {changed.R.min():.2f} to {changed.R.max():.2f}"]
    # `raw` and `tuned` are now those of 1 uL/min
    errors = [apply(raw, rate, dict(tuned, **dict(zip(SEARCH_1ULMIN, values))))["error"]
              for values in itertools.product(*SEARCH_1ULMIN.values())]
    lines.append(f"{rate}, {len(errors)} combinations of thresholds: error {min(errors):+.1f} to {max(errors):+.1f}%")
    write_lines(OUT_DIR, "filters.txt", lines)


# ============================================================================
# tail
# ============================================================================

def tail():
    """SI S6 and Fig. S2: the 180 nL/min CTracks velocities scaled to 1 uL/min (creeping flow) are weighted by the
    simulated recall and compared with the velocities measured at 1 uL/min."""
    interstitial = interstitial_velocities()
    u = interstitial["1ulmin"]
    scale = u / interstitial["180nlmin"]
    slower, measured = (load_vectors(DATASETS[rate], "CTracks") for rate in ("180nlmin", "1ulmin"))
    expected, expected_axial = slower.speed * scale, -slower.vz * scale
    weight = logistic_recall(expected, 1.0, SIMULATED_V50, SIMULATED_WIDTH)
    estimate = np.average(expected_axial, weights=weight)

    edges = np.arange(0, 80.1, 2.0)
    centres = (edges[:-1] + edges[1:]) / 2
    count_measured = np.histogram(measured.speed, edges)[0]
    count_expected = np.histogram(expected, edges)[0]
    count_weighted = np.histogram(expected, edges, weights=weight)[0]
    matched = (centres >= MATCHED_VELOCITIES[0]) & (centres < MATCHED_VELOCITIES[1])
    to_measured = count_measured[matched].sum() / count_expected[matched].sum()

    fast = expected >= SLOW_LIMIT
    estimate_fast = np.average(expected_axial[fast], weights=weight[fast])
    measured_fast = -measured.vz[measured.speed >= SLOW_LIMIT].mean()
    write_lines(OUT_DIR, "tail.txt", [
        f"Ratio of the interstitial velocities {scale:.2f}",
        f"Mean flow-direction velocity at 1 uL/min relative to the interstitial velocity: measured "
        f"{100 * (-measured.vz.mean() / u - 1):+.0f}%, scaled from 180 nL/min {100 * (expected_axial.mean() / u - 1):+.0f}%, "
        f"scaled and weighted by the simulated recall {100 * (estimate / u - 1):+.0f}%",
        f"Without the vectors below {SLOW_LIMIT:g} voxels/frame, the measured mean is "
        f"{100 * (measured_fast / estimate_fast - 1):+.0f}% from the estimate"])

    fraction = 1 / count_measured.sum()
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(6.5, 4.3), constrained_layout=True)
        for count, style in (
                (to_measured * count_expected, dict(color="0.55", lw=1.8, label=f"expected (180 nL/min × {scale:.2f})")),
                (to_measured * count_weighted, dict(color="k", ls="--", lw=1.5, label="expected × simulated recall "
                                                                                      f"($v_{{50}}$ = {SIMULATED_V50:.1f})")),
                (count_measured, dict(color="#1f5fbf", lw=2, label="measured 1 µL/min (CTracks)"))):
            ax.step(edges[:-1], np.maximum(count, 0.5) * fraction, where="post", **style)
        ax.set(yscale="log", ylim=(0.8 * fraction, 1500 * fraction), xlim=(0, 70), ylabel="Fraction of vectors",
               xlabel="Velocity magnitude (voxels/frame)")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}"))
        ax.legend(frameon=False, fontsize=8.5)
        save_figure(fig, OUT_DIR, "si_tail")


# ============================================================================
# fields
# ============================================================================

def interpolate(rate, method, mask_file, offset, regularisation, wall_spacing):
    """Velocity magnitude of the measured vectors, interpolated and regularised with the ptv_interpolation package (SI S8)
    on the CFD grid at half resolution. `mask_file` is the pore mask on the full volume, `offset` that of `rdl_offset`."""
    x0, y0, z0 = CROP_ORIGIN
    size = COLUMNS.stop - COLUMNS.start
    crop = [x0, x0 + size, y0, y0 + size, z0, ROWS.stop]
    data_offset = CROP_ORIGIN + offset if method == "RDL" else (0, 0, 0)
    vectors = DATASETS[rate]["rdl_csv" if method == "RDL" else "linked_csv"]
    with tempfile.TemporaryDirectory() as folder:
        field_file = os.path.join(folder, "field.tif")
        command = [os.path.join(PTV_INTERPOLATION_DIR, "venv", "Scripts", "python.exe"), "main.py", "--input", vectors,
                   "--mask", mask_file, "--output-tif", field_file, "--crop", *crop, "--data-offset", *data_offset,
                   "--downscale", 2, "--method", "sibson", "--sibson-neighbors", 40, "--divergence-free",
                   "--cleaning-method", "variational", "--cleaning-lambda", regularisation, "--iter", 5,
                   "--boundary-particles", "--boundary-sampling", wall_spacing, "--boundary-thickness", 2,
                   "--n-jobs", 8, "--no-plot"]
        result = subprocess.run([str(x) for x in command], cwd=PTV_INTERPOLATION_DIR, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(result.stderr[-2000:])
        return np.linalg.norm(tifffile.imread(field_file).astype(np.float64), axis=1)   # (z, component, y, x)


def log_peak(field):
    """99th percentile of log(1 + velocity), the upper end of the normalised scale."""
    return np.percentile(np.log1p(field[field > 0]), 99)


def log_normalise(field, peak):
    """log(1 + velocity) on a scale from 0 to 1."""
    return np.clip(np.log1p(field) / peak, 0, 1)


def fields():
    """Correlation of the interpolated fields with the CFD for all interpolation settings (SI S8), and Fig. 7."""
    cfd = tifffile.imread(os.path.join(CFD_DIR, "Umag.tif")).astype(np.float64)
    cfd_half = zoom(cfd, 0.5)
    cfd_peak = log_peak(cfd_half)
    lines = ["Correlation of the log-normalised interpolated velocity with the CFD in the pore space",
             "flow rate, regularisation weight, wall-point spacing: RDL, CTracks"]
    for rate, dataset in DATASETS.items():
        offset = rdl_offset(rate)
        with tempfile.TemporaryDirectory() as folder:
            mask_file = os.path.join(folder, "mask.tif")
            mask = np.roll(tifffile.imread(dataset["mask_file"]), offset[::-1], axis=(0, 1, 2))   # to the CFD grid
            tifffile.imwrite(mask_file, mask)
            pores = mask[ROWS, COLUMNS, COLUMNS] > 0.5
            pores_half = zoom(pores.astype(np.uint8), 0.5, order=0).astype(bool)
            all_settings = list(itertools.product(REGULARISATIONS, WALL_SPACINGS))
            with ThreadPoolExecutor(PARALLEL_INTERPOLATIONS) as pool:
                results = {(method, settings): pool.submit(interpolate, rate, method, mask_file, offset, *settings)
                           for settings in all_settings for method in METHODS}
            for settings in all_settings:
                field = {method: results[method, settings].result() for method in METHODS}
                peak = log_peak(np.stack(list(field.values())))   # the same scale for both methods
                r = [np.corrcoef(log_normalise(cfd_half, cfd_peak)[pores_half],
                                 log_normalise(field[method], peak)[pores_half])[0, 1] for method in METHODS]
                used = settings == (REGULARISATION, WALL_SPACING)
                lines.append(f"{rate}, {settings[0]}, {settings[1]}: {r[0]:.2f}, {r[1]:.2f}{' (paper)' if used else ''}")
                if used and rate == FIG7_RATE:
                    y = pores_half.shape[1] // 2 + round(offset[1] / 2)
                    field_figure({method: f[:, y] for method, f in field.items()}, cfd[:, 2 * y], pores[:, 2 * y], peak,
                                 cfd_peak)
    write_lines(OUT_DIR, "fields.txt", lines)


def fill_solid(image):
    """Give the pixels without velocity the value of the nearest pixel with one."""
    return image[tuple(distance_transform_edt(image <= 0, return_distances=False, return_indices=True))]


def field_figure(field, cfd, pores, peak, cfd_peak):
    """Fig. 7: velocity magnitude of both methods in one slice and its log-normalised difference to the CFD. The fields
    are enlarged to the resolution of the pore mask, so that the grains keep sharp edges."""
    field = {method: zoom(fill_solid(f), 2, order=1) for method, f in field.items()}
    cfd = log_normalise(fill_solid(cfd), cfd_peak)
    difference = {method: np.abs(cfd - log_normalise(f, peak)) for method, f in field.items()}
    height, width = pores.shape
    bar = 500 / VOXEL_UM   # length of the scale bar in pixels
    figure_width, figure_height, panel_width, top = 7.2, 6.5, 0.33, 0.955
    panel_height = panel_width * figure_width / figure_height * height / width
    with plt.rc_context({"font.size": 10}):
        fig = plt.figure(figsize=(figure_width, figure_height))
        for row, (images, limits, label, letters) in enumerate((
                (field, FIG7_VELOCITY_RANGE, "Velocity magnitude\n(voxels/frame)", ("(a)", "(b)")),
                (difference, (0, 1), "Normalised\nvelocity difference", ("(c)", "(d)")))):
            bottom = top - (row + 1) * panel_height - row * 0.03
            for column, method in enumerate(METHODS):
                ax = fig.add_axes([0.012 + 0.345 * column, bottom, panel_width, panel_height])
                ax.imshow(~pores, cmap="gray", alpha=0.5, vmin=0, vmax=1, interpolation="nearest")
                image = ax.imshow(np.ma.masked_where(~pores, images[method]), cmap="viridis", vmin=limits[0], vmax=limits[1],
                                  interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                ax.text(0.015, 0.98, letters[column], transform=ax.transAxes, ha="left", va="top", fontsize=13,
                        fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
                x, y = width - 12 - bar, height - 6   # lower left corner of the scale bar
                ax.add_patch(Rectangle((x - 12, y - 30), bar + 24, 30, facecolor="white", zorder=3))
                ax.add_patch(Rectangle((x, y - 26), bar, 5.2, facecolor="black", zorder=4))
                ax.text(x + bar / 2, y - 10, "500 µm", ha="center", va="center", fontsize=5.5, fontweight="bold", zorder=5)
                if row == 0:
                    ax.set_title(method, fontsize=15, fontweight="bold", pad=6)
            colour_bar = fig.colorbar(image, cax=fig.add_axes([0.715, bottom + 0.28 * panel_height, 0.03,
                                                              0.44 * panel_height]))
            colour_bar.ax.tick_params(labelsize=8)
            fig.text(0.892, bottom + 0.5 * panel_height, label, ha="center", va="center", fontsize=10.5)
        fig.add_artist(plt.Line2D([0.004, 0.70], [top - panel_height - 0.015] * 2, color="black", linewidth=3))
        save_figure(fig, OUT_DIR, "fig7_fields")


STEPS = {"numbers": numbers, "masks": masks, "filters": filters, "tail": tail, "fields": fields}

if __name__ == "__main__":
    for step in RUN_STEPS:
        STEPS[step]()
