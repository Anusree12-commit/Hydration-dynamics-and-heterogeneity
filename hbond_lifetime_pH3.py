import MDAnalysis as mda
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import (
     HydrogenBondAnalysis as HBA
)


# Journal-quality plotting parameters
plt.rcParams.update({
     "font.family": "serif",
     "font.serif": ["Times New Roman", "DejaVu Serif"],
     "mathtext.fontset": "stix",
})

# Input files: pH 3
topology_file = "4LYT.solv10.mod0.parm7"
trajectory_file = "4LYT.md1_ph3_0.05ps_4ns.nc"


# Residence-time-based cutoff
tau_max_ps = 35.0


# Biexponential model
def bi_exp(t, A1, tau1, tau2):
     # Enforce A1 + A2 = 1 during fitting.
     A2 = 1.0 - A1
     return A1*np.exp(-t/tau1) + A2*np.exp(-t/tau2)


# Load trajectory
u = mda.Universe(topology_file, trajectory_file)


# Read actual trajectory timestep
dt_ps = float(u.trajectory.dt)


# Hydrogen-bond analysis
hbonds = HBA(
     universe=u,
     donors_sel="resname WAT and name O",
     hydrogens_sel="resname WAT and name H1 H2",



    acceptors_sel="(protein or resname AS4 GL4) and (name O* or name N*)",
    d_h_cutoff=2.2,
    d_a_cutoff=3.3,
    d_h_a_angle_cutoff=130
)


# Run analysis
hbonds.run(verbose=True, step=1)


# Calculate hydrogen-bond autocorrelation
tau_max_frames = int(tau_max_ps / dt_ps)


tau_frames, C = hbonds.lifetime(
    tau_max=tau_max_frames,
    window_step=1
)


t_ps = tau_frames * dt_ps


# Remove invalid values
mask = np.isfinite(C) & (C > 1e-12)


t_ps = t_ps[mask]
C = C[mask]


# Apply residence-time-based cutoff
mask = t_ps <= tau_max_ps

t_ps = t_ps[mask]
C = C[mask]


# Normalize correlation function
C = C / C[0]


# Biexponential fitting
tmax = np.max(t_ps)


p0 = [0.5, max(dt_ps, 0.2*tmax), max(2*dt_ps, 1.5*tmax)]
bounds = ([0.0, 1e-6, 1e-6], [1.0, 100*tmax, 100*tmax])


# Unweighted least-squares fit: do not use sigma=C, which overweights
# the noisy long-time tail.
popt, pcov = curve_fit(
    bi_exp, t_ps, C, p0=p0, bounds=bounds, maxfev=80000
)


A1n, tau1, tau2 = popt
A2n = 1.0 - A1n





# Order the fast and slow components consistently.
if tau1 > tau2:
    tau1, tau2 = tau2, tau1
    A1n, A2n = A2n, A1n


tau_integral = A1n*tau1 + A2n*tau2


# Print results
print("\\n========== pH 3 Results ==========")
print(f"Trajectory timestep: {dt_ps:.5f} ps")
print(f"Residence-time cutoff: {tau_max_ps:.3f} ps")
print(f"A1: {A1n:.5f}")
print(f"tau1: {tau1:.5f} ps")
print(f"A2: {A2n:.5f}")
print(f"tau2: {tau2:.5f} ps")
print(f"Integrated lifetime: {tau_integral:.5f} ps")
print("==================================")


# Generate fitted curve
t_plot = np.linspace(t_ps.min(), t_ps.max(), 500)
fit_total = bi_exp(t_plot, A1n, tau1, tau2)


# Save correlation data
np.savetxt(
    "hbond_lifetime_pH3.dat",
    np.column_stack((t_ps, C)),
    header="Time(ps) Hydrogen_bond_autocorrelation",
    fmt="%.8f"
)

# Save fitted data
np.savetxt(
    "hbond_fit_pH3.dat",
    np.column_stack((t_plot, fit_total)),
    header="Time(ps) Biexponential_fit",
    fmt="%.8f"
)


# Plot correlation function
fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=300)


ax.plot(
    t_ps, C,
    'o',
    ms=4,
    color="#D32F2F",
    alpha=0.65,
    label="pH = 3 (MD)"
)




ax.plot(
    t_plot, fit_total,
    '-',
    lw=3,
    color="black",
    label="Biexponential fit"
)


# Relaxation regime boundary
bound1 = np.sqrt(tau1*tau2)


ax.axvline(
    bound1,
    color="gray",
    linestyle="--",
    lw=1.5,
    alpha=0.8
)


# Axis labels
ax.set_xlabel(r"$t\ \mathrm{(ps)}$", fontsize=28)
ax.set_ylabel(r"$C(t)$", fontsize=28)


ax.set_xlim(0, tau_max_ps)
ax.set_ylim(1e-3, 1.2)
ax.set_yscale("log")


# Tick parameters
ax.tick_params(
    direction="in",
    top=True,
    right=True,
    length=10,
    width=2,
    labelsize=22
)


ax.tick_params(
    direction="in",
    which="minor",
    top=True,
    right=True,
    length=5,
    width=1.5
)


# Axis borders
for spine in ax.spines.values():




      spine.set_linewidth(2.2)


ax.legend(
    fontsize=13,
      loc="upper right",
      frameon=False
)


plt.tight_layout()


# Save figure
plt.savefig(
      "hbond_correlation_pH3.png",
      dpi=600,
      bbox_inches="tight"
)


plt.show()
