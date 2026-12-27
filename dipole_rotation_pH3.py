import MDAnalysis as mda
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.optimize import curve_fit
from MDAnalysis.lib.distances import distance_array


topology_file = "4LYT.solv10.mod0.parm7"
trajectory_file = "4LYT.md1_ph3_0.05ps_4ns.nc"
u = mda.Universe(topology_file, trajectory_file)


protein = u.select_atoms("(protein or resname AS4 GL4) and not name H*")
water_residues = u.select_atoms("resname WAT").residues



dt_ps = float(u.trajectory.dt)
shell_cutoff = 5.0
dtmax = 200                           # maximum lag in frames
n_frames = len(u.trajectory)
if dt_ps <= 0 or dtmax >= n_frames:
    raise ValueError("Check trajectory timestep and dtmax.")


# Build fixed atom-index arrays once; do not repeatedly select atoms
# inside the frame/time-origin loops.
water_o, water_h1, water_h2, water_resids = [], [], [], []
for residue in water_residues:
    O = residue.atoms.select_atoms("name O")
    H1 = residue.atoms.select_atoms("name H1")
    H2 = residue.atoms.select_atoms("name H2")
    if len(O) == len(H1) == len(H2) == 1:
        water_o.append(O.indices[0])
        water_h1.append(H1.indices[0])
        water_h2.append(H2.indices[0])
        water_resids.append(residue.resid)


water_o = np.asarray(water_o, dtype=int)
water_h1 = np.asarray(water_h1, dtype=int)
water_h2 = np.asarray(water_h2, dtype=int)
n_waters = len(water_o)
if n_waters == 0:
    raise RuntimeError("No WAT residues with O, H1 and H2 atoms were found.")


dipoles = np.empty((n_frames, n_waters, 3), dtype=np.float32)
in_shell = np.zeros((n_frames, n_waters), dtype=bool)

# One pass through the trajectory: precompute dipoles and hydration-shell
# membership. This avoids rereading every frame for every lag.
for iframe, ts in enumerate(tqdm(u.trajectory, desc="Precomputing water data")):
    pos = u.atoms.positions
    vec = 0.5 * (pos[water_h1] + pos[water_h2]) - pos[water_o]
    norm = np.linalg.norm(vec, axis=1)
    dipoles[iframe] = vec / norm[:, None]


    d = distance_array(pos[water_o], protein.positions, box=ts.dimensions)
    in_shell[iframe] = np.min(d, axis=1) <= shell_cutoff


# Biexponential with the amplitude constraint imposed during fitting.
def biexponential(t, A1, tau1, tau2):
    A2 = 1.0 - A1
    return A1*np.exp(-t/tau1) + A2*np.exp(-t/tau2)


correlation = np.full(dtmax, np.nan)
counts = np.zeros(dtmax, dtype=np.int64)





for lag in tqdm(range(dtmax), desc="Orientational correlation"):
    dot_sum = 0.0
    n_pairs = 0
    for t0 in range(n_frames - lag):
        ids = np.flatnonzero(in_shell[t0])
        if ids.size == 0:
            continue
        dots = np.einsum("ij,ij->i", dipoles[t0, ids],
                            dipoles[t0 + lag, ids])
        dot_sum += np.sum(dots)
        n_pairs += ids.size
    if n_pairs:
        correlation[lag] = dot_sum / n_pairs
        counts[lag] = n_pairs


time = np.arange(dtmax) * dt_ps
valid = np.isfinite(correlation) & (counts > 0)
fit_mask = valid & (time > 0)
if np.count_nonzero(fit_mask) < 5:
    raise RuntimeError("Insufficient valid points for biexponential fitting.")


p0 = [0.5, max(dt_ps, 1.0), max(2*dt_ps, 10.0)]
params, covariance = curve_fit(
    biexponential, time[fit_mask], correlation[fit_mask],
    p0=p0, bounds=([0.0, 1e-6, 1e-6], [1.0, np.inf, np.inf]),
    maxfev=50000
)
A1, tau1, tau2 = params
A2 = 1.0 - A1
if tau1 > tau2:
    tau1, tau2 = tau2, tau1
    A1, A2 = A2, A1
tau_rot = A1*tau1 + A2*tau2
fit_curve = biexponential(time, A1, tau1, tau2)


np.savetxt("dipole_correlation_pH3.dat",
           np.column_stack((time, correlation, fit_curve, counts)),
           header="Time(ps) C_mu(t) Biexponential_fit Number_of_pairs",
           fmt=["%.6f", "%.8e", "%.8e", "%d"])
with open("dipole_fit_pH3.dat", "w") as f:
    f.write("# Dipole rotational relaxation: pH 3\n")
    f.write(f"A1 = {A1:.8f}\ntau1 = {tau1:.8f} ps\n")
    f.write(f"A2 = {A2:.8f}\ntau2 = {tau2:.8f} ps\n")
    f.write(f"tau_rot = {tau_rot:.8f} ps\n")


plt.rcParams.update({"font.family": "serif",
                       "font.serif": ["Times New Roman", "DejaVu Serif"],
                       "mathtext.fontset": "stix"})
fig, ax = plt.subplots(figsize=(7, 5), dpi=300)




ax.plot(time[valid], correlation[valid], "o", ms=4, label="MD simulation")
ax.plot(time, fit_curve, "-", lw=2, label="Biexponential fit")
ax.set_xlabel(r"$t\ \mathrm{(ps)}$", fontsize=16)
ax.set_ylabel(r"$C_{\mu}(t)$", fontsize=16)
ax.set_xlim(0, time[-1])
ax.tick_params(which="both", direction="in", top=True, right=True)
ax.minorticks_on()
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("dipole_correlation_pH3.png", dpi=600, bbox_inches="tight")
plt.show()
