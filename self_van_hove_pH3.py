import MDAnalysis as mda
import numpy as np
from MDAnalysis.lib.distances import distance_array, minimize_vectors

topology = "4LYT.solv10.mod0.parm7"
trajectory = "4LYT.md1_ph3_0.05ps_4ns.nc"
u = mda.Universe(topology, trajectory)


water = u.select_atoms("resname WAT and name O")
protein = u.select_atoms("(protein or resname AS4 GL4) and not name H*")


dt_ps = float(u.trajectory.dt)
if dt_ps <= 0:
    raise ValueError("Invalid trajectory timestep.")


# Requested lag times; each is converted to the nearest trajectory frame.
requested_times = np.array([2., 4., 6., 8., 10., 12.])
lags = np.rint(requested_times / dt_ps).astype(int)
if np.any(lags < 1) or np.max(lags) >= len(u.trajectory):
    raise ValueError("Requested lag is outside the available trajectory.")
actual_times = lags * dt_ps


dr = 0.05                          # radial-bin width in Angstrom
rmax = 10.0                          # verify convergence against larger rmax
edges = np.arange(0.0, rmax + dr, dr)
r = 0.5 * (edges[:-1] + edges[1:])
shell_volumes = (4.0*np.pi/3.0) * (edges[1:]**3 - edges[:-1]**3)


origin_stride = 10
all_Gs = np.zeros((len(lags), len(r)), dtype=float)
n_origins = np.zeros(len(lags), dtype=int)


max_lag = int(np.max(lags))
for frame0 in range(0, len(u.trajectory) - max_lag, origin_stride):
    ts0 = u.trajectory[frame0]
    box0 = ts0.dimensions.copy()
    water0 = water.positions.copy()
    d0 = distance_array(water0, protein.positions, box=box0)
    selected = np.flatnonzero(np.min(d0, axis=1) <= 5.0)
    if selected.size == 0:
        continue


    initial = water0[selected].copy()
    for j, lag in enumerate(lags):
        ts = u.trajectory[frame0 + int(lag)]
        final = water.positions[selected].copy()
        disp = minimize_vectors(final - initial, ts.dimensions)
        radius = np.linalg.norm(disp, axis=1)
        counts, _ = np.histogram(radius, bins=edges)




        # Per-origin probability density per unit volume.
        all_Gs[j] += counts / (selected.size * shell_volumes)
        n_origins[j] += 1

with open("self_van_hove_hydration_pH3.dat", "w") as f:
    f.write("# Radial self Van Hove function; units: Angstrom^-3\n")
    for j, t in enumerate(actual_times):
        if n_origins[j] == 0:
            continue
        Gs = all_Gs[j] / n_origins[j]
        f.write(f"# Time interval: {t:.6f} ps\n")
        for ri, gi in zip(r, Gs):
            f.write(f"{t:.6f} {ri:.6f} {gi:.10e}\n")


print("Saved self_van_hove_hydration_pH3.dat")

