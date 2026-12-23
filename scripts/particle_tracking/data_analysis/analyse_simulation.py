"""Simulated benchmark: the simulation numbers of Sec. III B and IV B, Table S1 and SI S4, S7, S9 and S11, and
Figs 9-11 and S3-S6.

Run this file directly; RUN_STEPS selects the steps:
    main_run     the run of the paper against RDL. Writes numbers.txt and all figures. (1 min)
    extra_runs   ablation, robustness and repeated runs. Writes extra_runs.txt. (5 min)
Everything is written to PAPER_RESULTS_DIR/analyse_simulation and the numbers are also printed. The input folders are
set below.

Velocities are net displacements over one rotation (voxels/frame). A rotation is one frame.
"""
import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [_REPO, os.path.join(_REPO, "src")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # the analysis runs on the CPU

import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.special import erfc

from scripts.particle_tracking.data_analysis.analysis_functions import ZENODO_DIR, PAPER_RESULTS_DIR, \
    first_existing, write_lines, save_figure, load_gt_rotations, load_gt_ids, straight_tracks, match_tracks_curve, \
    test_endpoints, logistic_recall, fit_recall, angle_between, plot_abs_velocity_errors, plot_angle_err

# ============================================================================
# Settings
# ============================================================================
RUN_STEPS = [   # comment out the steps that should not run
    "main_run",     # numbers and figures of the paper's run (1 min)
    "extra_runs",   # Table S1, repeated runs, confidence interval of the v50 ratio (5 min)
]

# --- Data ---
SIM_DIR = first_existing(os.path.join(ZENODO_DIR, r"Simulation v2\Processed results\Simulated"),
                         os.path.join(ZENODO_DIR, r"Processed results\Simulated"))
GROUND_TRUTH = os.path.join(SIM_DIR, "ground_truth_rotations.npz")
RDL_CSV = os.path.join(SIM_DIR, "rdl_results", "simulated_cleantest__velocityPoints.csv")
RDL_TRAJECTORIES_CSV = os.path.join(SIM_DIR, "rdl_results", "simulated_cleantest__trajectories.csv")
CFD_DIR = os.path.join(ZENODO_DIR, r"Raw data\Simulation\fields")
EXTRA_RUNS_DIR = os.path.join(SIM_DIR, "extra_runs")
OUT_DIR = os.path.join(PAPER_RESULTS_DIR, "analyse_simulation")

# --- Scoring ---
ROTATIONS = range(1, 15)        # rotation 0 starts without propagated particles and is not scored
NUM_TIMES = 851                 # projections per rotation, the times at which the true positions are given
TOLERANCE = 1.73                # one voxel diagonal
SIMULATED_Z = (20.0, 480.0)     # axial range of the simulated particles; tracks outside it do not count for precision
MIN_PATH_LENGTH = 0.5           # particles that move less (voxels) are left out of the recall by linearity
NEAR_MISS = 5.0                 # false tracks with a mean distance below this to a true path are near misses (voxels)
MIN_TRUE = 10                   # recall bins (1 voxel/frame wide) with fewer true particles are left out
MIN_RECONSTRUCTED = 20          # precision bins with fewer reconstructed tracks are left out
BULTREYS_2022_VELOCITY = 0.62   # interstitial velocity of Bultreys et al. (2022), voxels/frame


def erf_recall(v, r0, v50, w):
    """Recall curve with the shape of an error function, as an alternative to `logistic_recall`."""
    return r0 * 0.5 * erfc((v - v50) / (np.sqrt(2) * w))


# --- Fits of the recall curve. Bins below `fit_above` are left out; MAIN_FIT is the one of the paper (Fig. 9) ---
FIT_VARIANTS = {
    "bins above 1 voxel/frame": dict(fit_above=1),
    "all bins": dict(),
    "fixed asymptote": dict(fix_asymptote=True),
    "least squares": dict(least_squares=True),
    "error function": dict(model=erf_recall),
}
MAIN_FIT = "bins above 1 voxel/frame"
PLATEAU = {"CTracks": (1, 12), "RDL": (0, 2)}   # velocities over which the recall is averaged for the asymptote
NUM_RESAMPLES = 200                             # per CTracks run and fit variant

# --- Extra runs (recon_simulated_linear.py with other SIM_ARMS or seeds) ---
TABLE_S1_RUNS = {
    "repeat_seed4_0": "CTracks", "full_no_insert": "no particle insertion", "full_no_propagate": "no propagation",
    "full_no_shake": "no perturbation", "full_true_shape": "fixed attenuation",
    "full_bg_tmin": "minimum background, with residue", "full_bg_tmin_noise": "minimum background, particle-free",
    "full_mismatch": "different generation settings", "full_matrix": "porous matrix"}
COR_TRIAL_RUNS = {"trial_mismatch_corfit": "fitted", "trial_mismatch_fixcor": "not fitted"}
REPEATS = ["repeat_seed4_0", "repeat_seed5_1", "repeat_seed6_2", "repeat_seed5_1_n2000", "repeat_seed6_2_n3000"]
NUM_MERGED = 3                  # the first three repeats are used for the merged result and the confidence interval

VELOCITY_BANDS = ((0, 2), (2, 5), (5, 10), (10, 15), (15, 25), (25, 40))

# --- Figures ---
COLOURS = {"CTracks": "blue", "RDL": "red"}
MARKERS = {"CTracks": "D", "RDL": "o"}
FIGURE_STYLE = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
MAX_PLOT_VELOCITY = 45
TOLERANCE_SHADES = {1.0: {"RDL": "#ffb0a0", "CTracks": "#9cc3ff"}, 1.73: {"RDL": "#ff0000", "CTracks": "#0000ff"},
                    2.5: {"RDL": "#8b0000", "CTracks": "#00005c"}}      # tolerances of Fig. S5
PRECISION_BINS = np.array([0, 2, 4, 6, 8, 10, 15, 20, 25, 30, 35, 40, 45.0])               # Fig. S6
DEVIATION_BINS = np.array([0, .05, .1, .2, .3, .4, .6, .8, 1.2])                           # Fig. S4


# ============================================================================
# Loading and scoring
# ============================================================================

def load_ctracks(folder, rotations=ROTATIONS):
    """CTracks tracks per rotation, (N, NUM_TIMES, 3), from the control points in params_rot<i>.npy."""
    tracks = []
    for i in rotations:
        result = np.load(os.path.join(folder, "ctracks_trajectories", f"params_rot{i}.npy"), allow_pickle=True).item()
        points = result["reconstruction"][0].astype(np.float64)
        tracks.append(straight_tracks(points[:, 0], points[:, -1], NUM_TIMES))
    return tracks


def load_rdl(rotations=ROTATIONS):
    """RDL tracks per rotation, (N, NUM_TIMES, 3), from the mean position and displacement of each detection."""
    table = pd.read_csv(RDL_CSV).iloc[1:]   # the first row is a placeholder of zeros
    tracks = []
    for i in rotations:
        rows = table[table.frame == i]
        position, velocity = rows[["x", "y", "z"]].to_numpy(float), rows[["vx", "vy", "vz"]].to_numpy(float)
        tracks.append(straight_tracks(position - velocity / 2, position + velocity / 2, NUM_TIMES))
    return tracks


def match_endpoints(true_tracks, tracks, tolerance):
    """The matching rule of the first submission: the summed distance between the start and end points, with each true
    path approximated by a straight line through its mean position."""
    centre, half = true_tracks.mean(axis=1), net_velocity(true_tracks) / 2
    return test_endpoints(straight_tracks(centre - half, centre + half, 2), tracks, tolerance)[2]


def net_velocity(tracks):
    return tracks[:, -1] - tracks[:, 0]


def linearity(tracks):
    """End-to-end distance divided by path length (1 for a particle at rest), and the path length."""
    path = np.linalg.norm(np.diff(tracks, axis=1), axis=2).sum(axis=1)
    return np.where(path > 0, np.linalg.norm(net_velocity(tracks), axis=1) / np.where(path > 0, path, 1), 1.0), path


class Score:
    """The tracks of all rotations matched one-to-one to the true tracks. True and reconstructed tracks are numbered
    over all rotations.

    found       per true track: matched by a reconstructed track
    correct     per reconstructed track: matches a true track
    counted     per reconstructed track: counts for precision (inside SIMULATED_Z halfway the rotation, or correct)
    true_index, index   the matched pairs
    """

    def __init__(self, true_tracks, tracks, tolerance=TOLERANCE, match=match_tracks_curve):
        pairs = [match(g, r, tolerance=tolerance) for g, r in zip(true_tracks, tracks)]
        true_start = np.cumsum([0] + [len(g) for g in true_tracks])
        start = np.cumsum([0] + [len(r) for r in tracks])
        self.true_index = np.concatenate([g + n for (g, _), n in zip(pairs, true_start)])
        self.index = np.concatenate([r + n for (_, r), n in zip(pairs, start)])
        self.found = np.zeros(true_start[-1], bool)
        self.found[self.true_index] = True
        self.correct = np.zeros(start[-1], bool)
        self.correct[self.index] = True
        mid_z = np.concatenate([r[:, r.shape[1] // 2, 2] for r in tracks])
        self.counted = self.correct | ((mid_z >= SIMULATED_Z[0]) & (mid_z <= SIMULATED_Z[1]))

        self.true_velocity = np.concatenate([net_velocity(g) for g in true_tracks])
        self.true_speed = np.linalg.norm(self.true_velocity, axis=1)
        self.velocity = np.concatenate([net_velocity(r) for r in tracks])
        self.speed = np.linalg.norm(self.velocity, axis=1)

    def recall(self, select=slice(None)):
        return self.found[select].mean()

    def precision(self, select=True):
        return self.correct[self.counted & select].mean()

    def fit(self, select=slice(None)):
        """(r0, v50, w) of the recall curve."""
        return fit_variant(*recall_counts(self.true_speed[select], self.found[select]), MAIN_FIT)

    def summary(self):
        """Recall, precision, F1 and v50, the columns of Table S1."""
        r, p = self.recall(), self.precision()
        return f"recall {r:.3f}, precision {p:.3f}, F1 {2 * r * p / (r + p):.3f}, v50 {self.fit()[1]:.1f}"


def in_band(values, low, high):
    return (values >= low) & (values < high)


def by_band(values, bands, text):
    """"low-high: text(selection)" for every band of `values`."""
    return ", ".join(f"{low:g}-{high:g}: {text(in_band(values, low, high))}" for low, high in bands)


# ============================================================================
# Recall curve
# ============================================================================

def recall_counts(true_speed, found):
    """Per velocity bin of 1 voxel/frame with at least MIN_TRUE true tracks: centre, true tracks, found tracks."""
    edges = np.arange(np.ceil(true_speed.max()) + 1)
    n_true, _ = np.histogram(true_speed, edges)
    n_found, _ = np.histogram(true_speed[found], edges)
    keep = n_true >= MIN_TRUE
    return (edges[:-1] + 0.5)[keep], n_true[keep], n_found[keep]


def plateau_recall(v, n_true, n_found, method):
    keep = in_band(v, *PLATEAU[method])
    return n_found[keep].sum() / n_true[keep].sum()


def fit_variant(v, n_true, n_found, variant, method=None):
    """(r0, v50, w) of one of the FIT_VARIANTS. `method` gives the plateau for the fixed asymptote."""
    options = dict(FIT_VARIANTS[variant])
    keep = v > options.pop("fit_above", 0)
    if options.pop("fix_asymptote", False):
        options["asymptote"] = plateau_recall(v, n_true, n_found, method)
    return fit_recall(v[keep], n_true[keep], n_found[keep], **options)


def velocity_at_recall(params, variant, level):
    """Velocity at which a fitted curve drops below a fixed recall, NaN if it never reaches it."""
    v = np.linspace(0, 100, 20001)
    recall = FIT_VARIANTS[variant].get("model", logistic_recall)(v, *params)
    return v[np.argmax(recall < level)] if recall[0] >= level else np.nan


def equivalent_width(v, n_true, n_found, method):
    """Area under the recall curve divided by its plateau (voxels/frame)."""
    return (n_found / n_true).sum() / plateau_recall(v, n_true, n_found, method)


def detection_limit_ratios(ctracks_runs, rdl):
    """CTracks / RDL ratio of v50 and of other definitions of the detection limit (SI S11), and the 95% interval of the
    v50 ratio: for every CTracks run and fit variant, the detections in each bin are resampled for both methods and
    both curves are fitted again."""
    rng = np.random.default_rng(1)
    v, n_true, n_rdl = recall_counts(rdl.true_speed, rdl.found)
    rdl_fits = {variant: fit_variant(v, n_true, n_rdl, variant, "RDL") for variant in FIT_VARIANTS}
    lines, resampled, at_20 = [], [], []
    for run, score in ctracks_runs.items():
        _, _, n_ct = recall_counts(score.true_speed, score.found)
        ratios = {}
        for variant in FIT_VARIANTS:
            fit = fit_variant(v, n_true, n_ct, variant, "CTracks")
            ratios[variant] = fit[1] / rdl_fits[variant][1]
            at_20.append(velocity_at_recall(fit, variant, 0.2) / velocity_at_recall(rdl_fits[variant], variant, 0.2))
            for _ in range(NUM_RESAMPLES):
                ct, rd = (fit_variant(v, n_true, rng.binomial(n_true, n / n_true), variant, method)
                          for n, method in ((n_ct, "CTracks"), (n_rdl, "RDL")))
                resampled.append(ct[1] / rd[1])
        width = equivalent_width(v, n_true, n_ct, "CTracks") / equivalent_width(v, n_true, n_rdl, "RDL")
        lines.append(f"  {run}: " + ", ".join(f"{name} {x:.2f}" for name, x in ratios.items()) +
                     f"; area under the curve / plateau {width:.2f}")
    low, high = np.percentile(resampled, [2.5, 97.5])
    return (["v50 ratio CTracks / RDL per fit variant"] + lines +
            [f"  95% interval {low:.2f}-{high:.2f}",
             f"  ratio at 20% recall, all runs and variants: {min(at_20):.2f}-{max(at_20):.2f}"])


# ============================================================================
# Numbers of the main run
# ============================================================================

def detection_numbers(scores, true_tracks, tracks):
    """Recall, precision and detection limit (Sec. IV B, Table S1, SI S9, S11)."""
    lines = [f"True tracks: {len(scores['RDL'].found)}, {len(scores['RDL'].found) / len(ROTATIONS):.0f} per rotation; "
             f"mean flow-direction velocity {-scores['RDL'].true_velocity[:, 2].mean():.2f}"]
    fixed_recall = {}
    for method, s in scores.items():
        fit = s.fit()
        v50_all = fit_variant(*recall_counts(s.true_speed, s.found), "all bins")[1]
        fixed_recall[method] = np.array([velocity_at_recall(fit, MAIN_FIT, level) for level in (0.2, 0.5, 0.8)])
        lines += [f"{method}: {s.summary()}; asymptote {fit[0]:.3f}, v50 with the 0-1 bin {v50_all:.1f}",
                  "  velocity at 20 / 50 / 80% recall: " + " / ".join(f"{x:.1f}" for x in fixed_recall[method])]
    ratio = lambda s: s["CTracks"].fit()[1] / s["RDL"].fit()[1]
    old_rule = {m: Score(true_tracks, tracks[m], match=match_endpoints) for m in tracks}
    lines += [f"v50 ratio {ratio(scores):.2f}; at 20 / 50% recall " +
              " / ".join(f"{x:.2f}" for x in (fixed_recall["CTracks"] / fixed_recall["RDL"])[:2]) +
              f"; v50 ratio with the matching rule of the first submission {ratio(old_rule):.2f}"]

    s = scores["CTracks"]
    axial = np.abs(s.true_velocity[:, 2]) / np.maximum(s.true_speed, 1e-9)
    lines.append(f"CTracks v50 for particles moving mainly along the rotation axis {s.fit(axial >= 0.9)[1]:.1f}, "
                 f"mainly in the plane {s.fit(axial <= 0.5)[1]:.1f}")
    return lines


def velocity_error_numbers(scores):
    """Velocity and angular errors of the matched tracks (Figs 10 and S3)."""
    bands = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 10), (10, 15), (15, 20), (20, 25), (25, 30)]
    lines = []
    for method, s in scores.items():
        v_true, v = s.true_velocity[s.true_index], s.velocity[s.index]
        speed, error = s.true_speed[s.true_index], np.abs(s.speed[s.index] - s.true_speed[s.true_index])
        angle = angle_between(v_true, v)
        lines += [f"{method} velocity error: median {np.median(error):.2f}, 90th percentile {np.percentile(error, 90):.2f}, "
                  f"median below 6 voxels/frame {np.median(error[speed < 6]):.2f}",
                  "  true velocity: tracks, median error, median relative error, median angular error"]
        for low, high in bands:
            k = in_band(speed, low, high)
            if k.sum() >= MIN_RECONSTRUCTED:
                lines.append(f"  {low}-{high}: {k.sum()}, {np.median(error[k]):.2f}, "
                             f"{100 * np.median(error[k] / np.maximum(speed[k], 1e-9)):.1f}%, {np.nanmedian(angle[k]):.1f} deg")
    # error of one in-plane component, averaged over all directions in the plane, against the axial component
    s = scores["CTracks"]
    error = s.velocity[s.index] - s.true_velocity[s.true_index]
    error = error[in_band(s.true_speed[s.true_index], 5, 25)]
    phi = np.radians(np.arange(0, 180, 5))
    in_plane = np.median(np.abs(error[:, :1] * np.cos(phi) + error[:, 1:2] * np.sin(phi)))
    axial = np.median(np.abs(error[:, 2]))
    lines.append(f"CTracks velocity error per component at 5-25 voxels/frame: in-plane {in_plane:.3f}, axial {axial:.3f}, "
                 f"ratio {in_plane / axial:.2f}")
    return lines


def persistence_numbers(score, true_tracks):
    """Is a particle slower than 10 voxels/frame that is found (missed) also found (missed) in the next rotation?"""
    rotation = np.repeat(np.arange(len(true_tracks)), [len(g) for g in true_tracks])
    table = pd.DataFrame(dict(particle=np.concatenate(load_gt_ids(GROUND_TRUTH, ROTATIONS)), rotation=rotation,
                              found=score.found))[score.true_speed < 10]
    following = table.assign(rotation=table.rotation - 1)
    pairs = table.merge(following, on=["particle", "rotation"], suffixes=("", "_next"))
    stays_found = pairs.found_next[pairs.found].mean()
    stays_missed = 1 - pairs.found_next[~pairs.found].mean()
    return [f"CTracks below 10 voxels/frame: found again after found {stays_found:.3f}, missed again after missed "
            f"{stays_missed:.3f}"]


def recall_by_condition_numbers(score, true_tracks):
    """CTracks recall by linearity (Sec. IV B), at the edges of the field of view (SI S7) and by particle density
    (SI S11)."""
    everything = np.concatenate(true_tracks)
    linear, path = linearity(everything)
    moving = path >= MIN_PATH_LENGTH
    z = everything[..., 2]   # outside the field of view, the true positions are held at z = 20 or 480
    entering, leaving = (z > SIMULATED_Z[1] - 0.5).sum(axis=1) > 5, (z < SIMULATED_Z[0] + 0.5).sum(axis=1) > 5
    edge = entering | leaving
    neighbour, same_rows = [], []
    for g in true_tracks:
        middle = g[:, NUM_TIMES // 2]
        neighbour.append(cKDTree(middle).query(middle, k=2)[0][:, 1])
        same_rows.append((np.abs(middle[:, None, 2] - middle[None, :, 2]) <= 3).sum(axis=1) - 1)
    neighbour, same_rows = np.concatenate(neighbour), np.concatenate(same_rows)
    few, many = np.percentile(same_rows, [20, 80])
    recall = score.recall
    return ["CTracks recall by linearity: " + by_band(
                linear, ((0, 0.9), (0.9, 0.95), (0.95, 0.975), (0.975, 1.01)), lambda k: f"{recall(k & moving):.2f}"),
            f"CTracks recall entering {recall(entering):.2f}, leaving {recall(leaving):.2f}, others {recall(~edge):.2f}; "
            f"entering or leaving: {100 * edge.mean():.1f}% of the tracks",
            f"Median nearest-neighbour distance {np.median(neighbour):.1f} voxels; CTracks recall without a neighbour "
            f"within 30 voxels {recall(neighbour >= 30):.2f}, with one within 10 voxels {recall(neighbour < 10):.2f}",
            f"CTracks recall of the fifth sharing the fewest detector rows {recall(same_rows <= few):.2f}, the most "
            f"{recall(same_rows >= many):.2f}"]


def interstitial_velocity_numbers(true_tracks):
    """Interstitial velocity of the simulated flow (Sec. III B): the mean axial CFD velocity in the pores, converted from
    m/s to voxels/frame by a least-squares fit to the true velocities at the particle positions."""
    pores = tifffile.imread(os.path.join(CFD_DIR, "mask.tif")) > 0
    cfd_vz = tifffile.imread(os.path.join(CFD_DIR, "Uz.tif")).astype(np.float32)
    tracks = np.concatenate(true_tracks)
    times = slice(25, NUM_TIMES - 25, 50)
    vz = (np.gradient(tracks[..., 2], axis=1) * NUM_TIMES)[:, times].ravel()
    zyx = tracks[:, times].reshape(-1, 3).T[::-1]
    inside = map_coordinates(pores.astype(np.float32), zyx, order=0) > 0.5
    cfd_at_particles = map_coordinates(cfd_vz, zyx, order=1)[inside]
    scale = np.sum(vz[inside] * cfd_at_particles) / np.sum(cfd_at_particles ** 2)
    rows = slice(*(int(z) for z in SIMULATED_Z))
    velocity = abs(scale * cfd_vz[rows][pores[rows]].mean())
    return [f"Interstitial velocity of the simulated flow {velocity:.1f}, {velocity / BULTREYS_2022_VELOCITY:.0f}x "
            f"Bultreys et al. (2022)"]


# ============================================================================
# Figures of the main run (the functions return the numbers behind them, if any)
# ============================================================================

def draw_fit(ax, score, colour, marker, **style):
    """Draw the fitted recall curve with a marker at v50, and return v50."""
    r0, v50, w = score.fit()
    v = np.linspace(1, MAX_PLOT_VELOCITY, 500)
    ax.plot(v, 100 * logistic_recall(v, r0, v50, w), color=colour, lw=2, zorder=2, **style)
    ax.plot(v50, 100 * r0 / 2, marker, color=colour, ms=7, mec="k", mew=0.6, zorder=5)
    return v50


def legend_by_method(ax, handles):
    """Legend with one column per method, headed by its name. `handles` holds the entries of each method."""
    columns = [h for method, entries in handles.items() for h in [Line2D([], [], ls="none", label=method), *entries]]
    for text in ax.legend(handles=columns, ncol=len(handles), frameon=False, fontsize=9, loc="upper right").get_texts():
        if text.get_text() in handles:
            text.set_fontweight("bold")


def recall_figure(scores):
    """Fig. 9: recall per velocity bin with its binomial standard error, and the fitted curves."""
    with plt.rc_context(FIGURE_STYLE):
        fig, ax = plt.subplots(figsize=(6, 4.2), constrained_layout=True)
        handles = []
        for method, score in scores.items():
            colour = COLOURS[method]
            v, n_true, n_found = recall_counts(score.true_speed, score.found)
            recall = n_found / n_true
            error = np.sqrt(recall * (1 - recall) / n_true)
            for bins, face in ((v > 1, colour), (v < 1, "white")):   # open marker: bin left out of the fit
                ax.errorbar(v[bins], 100 * recall[bins], yerr=100 * error[bins], fmt="o", ms=4, mfc=face, mec="k",
                            mew=0.5, color=colour, elinewidth=0.8, zorder=4)
            v50 = draw_fit(ax, score, colour, "D", alpha=0.5)
            handles.append(Line2D([], [], color=colour, lw=2, alpha=0.5, label=f"{method}: $v_{{50}}$ = {v50:.1f}"))
        ax.set(xlim=(0, MAX_PLOT_VELOCITY), ylim=(0, 80), xlabel="Velocity magnitude (voxels/frame)", ylabel="Recall (%)")
        ax.legend(handles=handles, frameon=False, fontsize=9)
        save_figure(fig, OUT_DIR, "fig9_recall")


def linearity_figure(score, true_tracks):
    """Fig. 11: CTracks recall and median velocity along the path against the linearity of the true track."""
    linear, path = linearity(np.concatenate(true_tracks))
    moving = path >= MIN_PATH_LENGTH
    linear, path, found = linear[moving], path[moving], score.found[moving]
    edges = np.linspace(0, 1, 41)
    n_true, _ = np.histogram(linear, edges)
    n_found, _ = np.histogram(linear[found], edges)
    recall = np.divide(n_found, n_true, out=np.full(len(n_true), np.nan), where=n_true > 0)
    in_bin = np.clip(np.digitize(linear, edges) - 1, 0, len(n_true) - 1)
    velocity = [np.median(path[in_bin == i]) if n else np.nan for i, n in enumerate(n_true)]
    with plt.rc_context({"font.size": 18}):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax2 = ax.twinx()
        handles = [ax.stairs(100 * recall, edges, color="#1f77b4", linewidth=2, baseline=None, label="Recall"),
                   ax2.stairs(velocity, edges, color="#ff7f0e", linewidth=2, baseline=None, label="Velocity")]
        ax.set(xlabel="Linearity (Displacement / Path length)", ylabel="Recall (%)", ylim=(0, 70), xlim=(1.0, 0.8),
               xticks=[0.8, 0.85, 0.9, 0.95, 1.0])
        ax.tick_params(axis="x", pad=12)
        ax2.set(ylabel="Median particle velocity\n(voxels/frame)", ylim=(0, 60))
        ax.legend(handles=handles, loc="center right", frameon=False, fontsize="small", handlelength=1.2,
                  borderpad=0.2, labelspacing=0.3)
        fig.tight_layout()
        save_figure(fig, OUT_DIR, "fig11_linearity")


def error_figures(scores):
    """Figs 10 and S3: velocity and angular error of the matched tracks against the true velocity."""
    speeds, velocities = [], []
    for method in ("CTracks", "RDL"):
        s = scores[method]
        speeds.append((s.true_speed[s.true_index], s.speed[s.index]))
        velocities.append((s.true_velocity[s.true_index], s.velocity[s.index]))
    save_figure(plot_abs_velocity_errors(*speeds), OUT_DIR, "fig10_abs_velocity_error")
    save_figure(plot_angle_err(*velocities, tolerance=TOLERANCE), OUT_DIR, "si_angular_error")


def position_error_figure(scores, true_tracks, tracks):
    """Fig. S4: position error against the deviation of the true path from its least-squares straight line, for CTracks.
    Both are split into the components parallel and perpendicular to the beam (which rotates with the projections) and
    along the rotation axis, and averaged over the rotation (root mean square). The numbers are given for RDL too."""
    angle = np.linspace(0, 2 * np.pi, NUM_TIMES)
    zero, one = np.zeros(NUM_TIMES), np.ones(NUM_TIMES)
    components = {"Parallel to beam": ("tab:red", np.stack([-np.sin(angle), np.cos(angle), zero], axis=1)),
                  "Perpendicular to beam": ("tab:blue", np.stack([np.cos(angle), np.sin(angle), zero], axis=1)),
                  "Along rotation axis": ("tab:green", np.stack([zero, zero, one], axis=1))}
    line_basis = np.linalg.qr(np.stack([one, np.linspace(-0.5, 0.5, NUM_TIMES)], axis=1))[0]
    rms = lambda vectors, direction: np.sqrt(((vectors * direction).sum(axis=2) ** 2).mean(axis=1))
    lines = ["Position error by deviation of the true path from a straight line (voxels; medians per bin)"]
    with plt.rc_context({"font.size": 14}):
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        for method, s in scores.items():
            true = np.concatenate(true_tracks)[s.true_index]
            straight = np.einsum("ti,si,nsk->ntk", line_basis, line_basis, true, optimize=True)
            error = np.concatenate(tracks[method])[s.index] - true
            for name, (colour, direction) in components.items():
                deviation, size = rms(true - straight, direction), rms(error, direction)
                in_bin = np.digitize(deviation, DEVIATION_BINS) - 1
                bins = [in_bin == i for i in range(len(DEVIATION_BINS) - 1) if (in_bin == i).sum() >= 30]
                x, y = [np.median(deviation[k]) for k in bins], [np.median(size[k]) for k in bins]
                lines.append(f"  {method} {name.lower()}: " + ", ".join(f"{a:.2f}: {b:.2f}" for a, b in zip(x, y)))
                if method == "CTracks":
                    ax.plot(x, y, "-o", color=colour, lw=2, ms=6, label=name)
        ax.plot([0, 1.1], [0, 1.1], ":", color="0.5", lw=1.5)
        ax.legend(fontsize=11, loc="upper left", title="Position component", title_fontsize=11, alignment="left")
        ax.set(xlim=(0, 1.1), ylim=(0, None), xlabel="Deviation of the true path from a straight line (voxels)",
               ylabel="Position error, per component (voxels)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        save_figure(fig, OUT_DIR, "si_position_error")
    return lines


def tolerance_figure(true_tracks, tracks):
    """Fig. S5: fitted recall curves at other matching tolerances."""
    lines, handles = ["Matching tolerance"], {method: [] for method in tracks}
    with plt.rc_context(FIGURE_STYLE):
        fig, ax = plt.subplots(figsize=(6, 4.2), constrained_layout=True)
        for tolerance, shades in TOLERANCE_SHADES.items():
            v50 = {}
            for method, colour in shades.items():
                score = Score(true_tracks, tracks[method], tolerance)
                v50[method] = draw_fit(ax, score, colour, MARKERS[method])
                handles[method].append(Line2D([], [], color=colour, lw=2, marker=MARKERS[method], ms=6, mec="k", mew=0.6,
                                              label=f"{tolerance:g} voxel{'' if tolerance == 1 else 's'}, "
                                                    f"$v_{{50}}$ = {v50[method]:.1f}"))
                lines.append(f"  {tolerance:g} voxels, {method}: {score.summary()}")
            lines.append(f"  {tolerance:g} voxels, v50 ratio {v50['CTracks'] / v50['RDL']:.2f}")
        ax.set(xlim=(0, MAX_PLOT_VELOCITY), ylim=(0, 80), xlabel="Velocity magnitude (voxels/frame)", ylabel="Recall (%)")
        legend_by_method(ax, handles)
        save_figure(fig, OUT_DIR, "si_tolerance_curve")
    return lines


def load_confidence():
    """Per reconstructed track, in the order of the scores: fitted attenuation (CTracks) or brightness (RDL)."""
    attenuation = [np.load(os.path.join(SIM_DIR, "ctracks_trajectories", f"params_rot{i}.npy"),
                           allow_pickle=True).item()["reconstruction"][1][1].ravel() for i in ROTATIONS]
    detections = pd.read_csv(RDL_CSV).iloc[1:]
    detections = pd.concat([detections.loc[detections.frame == i, ["particle", "frame"]] for i in ROTATIONS])
    brightness = pd.read_csv(RDL_TRAJECTORIES_CSV)[["particle", "frame", "mass"]].drop_duplicates(["particle", "frame"])
    return {"RDL": detections.merge(brightness, how="left")["mass"].to_numpy(), "CTracks": np.concatenate(attenuation)}


def best_threshold(score, confidence):
    """The threshold on `confidence` with the highest F1."""
    def f1(threshold):
        keep = confidence >= threshold
        r, p = (score.correct & keep).sum() / len(score.found), score.precision(keep)
        return 2 * r * p / (r + p)
    return max(np.unique(np.quantile(confidence[score.counted], np.linspace(0, 0.98, 200))), key=f1)


def precision_figure(scores, confidence):
    """Fig. S6: precision against reconstructed velocity, for all tracks and for those above the best threshold."""
    centres = (PRECISION_BINS[:-1] + PRECISION_BINS[1:]) / 2
    lines, handles = ["Precision by reconstructed velocity"], {}
    with plt.rc_context(FIGURE_STYLE):
        fig, ax = plt.subplots(figsize=(6, 4.2), constrained_layout=True)
        for method, s in scores.items():
            above = confidence[method] >= best_threshold(s, confidence[method])
            lines.append(f"  {method} above the threshold: recall {(s.correct & above).sum() / len(s.found):.3f}, "
                         f"precision {s.precision(above):.3f}")
            handles[method] = []
            for name, keep, line, width, face in (("all tracks", True, "-", 2, COLOURS[method]),
                                                  ("above threshold", above, "--", 1.4, "white")):
                bins = [s.counted & keep & in_band(s.speed, *b) for b in zip(PRECISION_BINS[:-1], PRECISION_BINS[1:])]
                n = np.array([k.sum() for k in bins])
                shown = n >= MIN_RECONSTRUCTED
                p = np.array([s.precision(k) for k, show in zip(bins, shown) if show])
                style = dict(color=COLOURS[method], marker=MARKERS[method], ls=line, lw=width, ms=6, mfc=face, mec="k",
                             mew=0.6)
                ax.errorbar(centres[shown], 100 * p, yerr=100 * np.sqrt(p * (1 - p) / n[shown]), elinewidth=0.8,
                            zorder=4, **style)
                handles[method].append(Line2D([], [], label=name, **style))
                lines.append(f"  {method} {name}: " + ", ".join(
                    f"{low:g}-{high:g}: {100 * x:.0f}%" for low, high, x in
                    zip(PRECISION_BINS[:-1][shown], PRECISION_BINS[1:][shown], p)))
        ax.set(xlim=(0, MAX_PLOT_VELOCITY), ylim=(0, 102), xlabel="Reconstructed velocity magnitude (voxels/frame)",
               ylabel="Precision (%)")
        legend_by_method(ax, handles)
        save_figure(fig, OUT_DIR, "si_precision_velocity")
    return lines


def false_track_numbers(score, attenuation, true_tracks, ctracks):
    """What the false CTracks tracks at 20-25 voxels/frame are (SI S11): close to a true path, which is then often
    curved, or at the lower bound of the attenuation."""
    times = np.linspace(0, NUM_TIMES - 1, 12).astype(int)   # those of the matching
    distance, nearest_linearity = [], []
    for true, found in zip(true_tracks, ctracks):
        d = np.stack([np.linalg.norm(track - true[:, times], axis=2).mean(axis=1) for track in found[:, times]])
        distance.append(d.min(axis=1))
        nearest_linearity.append(linearity(true)[0][d.argmin(axis=1)])
    distance, nearest_linearity = np.concatenate(distance), np.concatenate(nearest_linearity)
    false = score.counted & ~score.correct & in_band(score.speed, 20, 25)
    near = false & (distance < NEAR_MISS)
    at_bound = attenuation < 1.01 * attenuation.min()
    return [f"False CTracks tracks at 20-25 voxels/frame: {near.sum() / false.sum():.2f} within {NEAR_MISS:g} voxels of a "
            f"true path, of which {(nearest_linearity[near] < 0.975).mean():.2f} with linearity below 0.975; "
            f"{at_bound[false].mean():.2f} at the lower attenuation bound (correct tracks at any velocity "
            f"{at_bound[score.correct].mean():.3f})"]


# ============================================================================
# Extra runs
# ============================================================================

def score_run(folder, rotations=ROTATIONS):
    """Tracks and Score of an extra run, over the rotations that it completed."""
    rotations = [i for i in rotations
                 if os.path.exists(os.path.join(folder, "ctracks_trajectories", f"params_rot{i}.npy"))]
    tracks = load_ctracks(folder, rotations)
    return tracks, Score(load_gt_rotations(GROUND_TRUTH, rotations), tracks)


def merge_runs(runs):
    """Per rotation, the tracks of the first run plus those of each later run that match none of the tracks so far."""
    merged = []
    for rotation in zip(*runs):
        kept = rotation[0]
        for tracks in rotation[1:]:
            duplicates, _ = match_tracks_curve(tracks, kept, tolerance=TOLERANCE)
            kept = np.concatenate([kept, np.delete(tracks, duplicates, axis=0)])
        merged.append(kept)
    return merged


def repeat_numbers(tracks, scores, true_tracks):
    """Merged result of the repeated runs, and how far two runs agree on the particles that both find (SI S11)."""
    merged, first = Score(true_tracks, merge_runs(tracks)), scores[0]
    differences, errors, overlap = [], [], []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        a, b = scores[a], scores[b]
        both, in_a, in_b = np.intersect1d(a.true_index, b.true_index, return_indices=True)
        velocity = a.velocity[a.index[in_a]]
        differences.append(np.linalg.norm(velocity - b.velocity[b.index[in_b]], axis=1))
        errors.append(np.linalg.norm(velocity - a.true_velocity[both], axis=1))
        overlap.append(len(both) / (a.found | b.found).sum())
    return [f"Merged result of {len(tracks)} runs: recall {merged.recall():.3f}, precision {merged.precision():.3f}; "
            "recall by true velocity, one run -> merged: " +
            by_band(first.true_speed, VELOCITY_BANDS, lambda k: f"{first.recall(k):.2f} -> {merged.recall(k):.2f}"),
            f"Two runs: {np.mean(overlap):.2f} of the particles found by either are found by both; their velocities differ "
            f"by a median of {np.median(np.concatenate(differences)):.2f} (90th percentile "
            f"{np.percentile(np.concatenate(differences), 90):.2f}), median error to the truth "
            f"{np.median(np.concatenate(errors)):.2f}"]


# ============================================================================
# Steps
# ============================================================================

def main_run():
    """numbers.txt and the figures of the main run."""
    true_tracks = load_gt_rotations(GROUND_TRUTH, ROTATIONS)
    tracks = {"RDL": load_rdl(), "CTracks": load_ctracks(SIM_DIR)}
    scores = {method: Score(true_tracks, tracks[method]) for method in tracks}
    confidence = load_confidence()

    recall_figure(scores)
    error_figures(scores)
    linearity_figure(scores["CTracks"], true_tracks)
    write_lines(OUT_DIR, "numbers.txt",
                detection_numbers(scores, true_tracks, tracks) + velocity_error_numbers(scores) +
                persistence_numbers(scores["CTracks"], true_tracks) +
                recall_by_condition_numbers(scores["CTracks"], true_tracks) +
                interstitial_velocity_numbers(true_tracks) +
                position_error_figure(scores, true_tracks, tracks) + tolerance_figure(true_tracks, tracks) +
                precision_figure(scores, confidence) +
                false_track_numbers(scores["CTracks"], confidence["CTracks"], true_tracks, tracks["CTracks"]))


def extra_runs():
    """extra_runs.txt: Table S1, the repeated runs and the confidence interval of the v50 ratio."""
    true_tracks = load_gt_rotations(GROUND_TRUTH, ROTATIONS)
    tracks, scores = {}, {}
    for run in dict.fromkeys([*TABLE_S1_RUNS, *REPEATS]):
        tracks[run], scores[run] = score_run(os.path.join(EXTRA_RUNS_DIR, run))
    lines = ["Table S1, with the recall by true velocity"]
    for run in scores:
        s = scores[run]
        lines += [f"  {TABLE_S1_RUNS.get(run, 'repeat')} ({run}): {s.summary()}",
                  "    " + by_band(s.true_speed, VELOCITY_BANDS, lambda k: f"{s.recall(k):.2f}")]
    for run, name in COR_TRIAL_RUNS.items():
        _, s = score_run(os.path.join(EXTRA_RUNS_DIR, run), rotations=(1, 2))
        lines.append(f"  trial over two rotations, centre of rotation {name}: recall {s.recall():.3f}")
    merged = REPEATS[:NUM_MERGED]
    lines += repeat_numbers([tracks[run] for run in merged], [scores[run] for run in merged], true_tracks)
    lines += detection_limit_ratios({run: scores[run] for run in merged}, Score(true_tracks, load_rdl()))
    write_lines(OUT_DIR, "extra_runs.txt", lines)


STEPS = {"main_run": main_run, "extra_runs": extra_runs}

if __name__ == "__main__":
    for step in RUN_STEPS:
        STEPS[step]()
