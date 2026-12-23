"""Per-rotation ground truth of the simulation (recon_simulated_linear.py), built once from an OpenFOAM
tracks_for_projection.csv (positions in voxels, one row per particle and projection time) and saved as an .npz.

A particle is usable while it is inside the crop and moving (after a trajectory ends, the csv repeats its last
position). Its usable stretches are cut into whole rotations and, as the flow is steady, each stretch can be placed at
any rotation of the scan. Stretches are placed in random order where the scan holds the fewest particles, until every
rotation has n_select particles. They may start before or end after the scan, which keeps the number of particles per
rotation constant. A stretch that comes within min_sep of a particle already placed is skipped, as overlapping spheres
would render as one."""
import os

import numpy as np
import pandas as pd

GT_BUILD = dict(
    rotations=15,
    proj_per_rot=851,
    n_select=1000,      # particles per rotation at which placement stops
    min_sep=4.0,        # voxels
    crop=((0, 400), (0, 400), (20, 480)),   # x, y, z ranges (voxels)
    n_sub=24,           # points per rotation at which the separation is checked
    seed=4,
)


def iter_particles(csv_path):
    """Yields (particle id, (T, 3) positions) per particle. The csv is too large to load whole; its rows are sorted by
    particle, so the last particle of each chunk is carried over to the next."""
    carry = None
    for chunk in pd.read_csv(csv_path, usecols=["particleID", "x", "y", "z"], chunksize=5_000_000,
                             dtype={"particleID": np.float64, "x": np.float32, "y": np.float32, "z": np.float32}):
        chunk = pd.concat([carry, chunk], ignore_index=True)
        last = chunk["particleID"] == chunk["particleID"].iloc[-1]
        for pid, rows in chunk[~last].groupby("particleID", sort=False):
            yield pid, rows[["x", "y", "z"]].to_numpy()
        carry = chunk[last]
    yield carry["particleID"].iloc[0], carry[["x", "y", "z"]].to_numpy()


def true_runs(flags):
    """(start, stop) of every run of consecutive True values."""
    edges = np.diff(np.r_[0, flags.astype(np.int8), 0])
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def usable_steps(positions):
    """Per time step: inside the crop and not standing still for half a rotation or longer."""
    low, high = np.transpose(GT_BUILD["crop"])
    usable = ((positions >= low) & (positions <= high)).all(axis=1)
    still = (np.diff(positions, axis=0) == 0).all(axis=1)
    for a, b in true_runs(still):
        if b - a >= GT_BUILD["proj_per_rot"] // 2:
            usable[a:b + 1] = False
    return usable


def find_stretches(csv_path):
    """Usable stretches of at least one rotation: (particle id, first time step, (rotations, n_sub, 3) positions)."""
    P = GT_BUILD["proj_per_rot"]
    sub = np.linspace(0, P - 1, GT_BUILD["n_sub"]).astype(int)
    stretches = []
    for pid, positions in iter_particles(csv_path):
        for a, b in true_runs(usable_steps(positions)):
            k = (b - a) // P
            if k:
                stretches.append((pid, a, positions[a:a + k * P].reshape(k, P, 3)[:, sub]))
    return stretches


def place_stretches(stretches):
    """Per rotation of the scan, the particles in it as (particle id, first time step)."""
    n_rot, P, n_select = GT_BUILD["rotations"], GT_BUILD["proj_per_rot"], GT_BUILD["n_select"]
    rng = np.random.default_rng(GT_BUILD["seed"])
    placed = [[] for _ in range(n_rot)]
    paths = [np.zeros((0, GT_BUILD["n_sub"], 3), dtype=np.float32) for _ in range(n_rot)]
    for i in rng.choice(len(stretches), size=len(stretches), replace=False):   # random order
        pid, first_step, path = stretches[i]
        length = min(len(path), n_rot)
        first = int(rng.integers(0, len(path) - length + 1))   # a stretch longer than the scan: use a random part

        counts = np.array([len(p) for p in placed])
        starts = range(-(length - 1), n_rot)
        windows = [counts[max(s, 0):s + length] for s in starts]
        occupancy = np.array([w.mean() if w.min() < n_select else np.inf for w in windows])
        start = starts[rng.choice(np.flatnonzero(occupancy == occupancy.min()))]

        # (rotation of the scan, rotation of the stretch)
        visible = [(r, first + r - start) for r in range(max(start, 0), min(start + length, n_rot))]
        if any(np.linalg.norm(paths[r] - path[j], axis=-1).min(initial=np.inf) < GT_BUILD["min_sep"]
               for r, j in visible):
            continue
        for r, j in visible:
            placed[r].append((pid, first_step + j * P))
            paths[r] = np.concatenate([paths[r], path[j][None]])
        if min(len(p) for p in placed) >= n_select:
            break
    return placed


def build_gt_rotations(csv_path, out_file):
    """Writes the ground truth to out_file: per rotation i the positions rot<i> (N, proj_per_rot, 3), the particle ids
    ids<i> and the first time steps starts<i>."""
    P = GT_BUILD["proj_per_rot"]
    placed = place_stretches(find_stretches(csv_path))
    rotations = [np.zeros((len(p), P, 3), dtype=np.float32) for p in placed]
    wanted = {}   # particle id: [(rotation, row, first time step)]
    for r, particles in enumerate(placed):
        for row, (pid, step) in enumerate(particles):
            wanted.setdefault(pid, []).append((r, row, step))
    for pid, positions in iter_particles(csv_path):   # second pass for the full paths
        for r, row, step in wanted.get(pid, ()):
            rotations[r][row] = positions[step:step + P]

    payload = {"n_rotations": np.int64(len(placed)), "proj_per_rot": np.int64(P)}
    for r, particles in enumerate(placed):
        payload[f"rot{r}"] = rotations[r]
        payload[f"ids{r}"] = np.array([pid for pid, _ in particles], dtype=np.float64)
        payload[f"starts{r}"] = np.array([step for _, step in particles], dtype=np.int64)
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    np.savez(out_file, **payload)
    print(f"wrote {out_file}: particles per rotation " + " ".join(str(len(a)) for a in rotations))
