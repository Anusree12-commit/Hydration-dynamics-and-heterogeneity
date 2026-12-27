import MDAnalysis as mda
import numpy as np


from MDAnalysis.lib.distances import (
      distance_array,
      minimize_vectors
)



# ============================================================
# 1. INPUT FILES AND ANALYSIS PARAMETERS
# ============================================================





topology = "4LYT.solv10.mod0.parm7"


trajectory = "4LYT.md1_ph3_0.05ps_4ns.nc"

u = mda.Universe(topology, trajectory)


water = u.select_atoms("resname WAT and name O")


# Protein heavy atoms
protein = u.select_atoms("(protein or resname AS4 GL4) and not name H*")


hydration_cutoff = 5.0      # Angstrom


# Requested time intervals in ps
requested_lags = np.array([
     0.05, 0.10, 0.50,
     1.0, 2.0, 4.0,
     6.0, 8.0, 10.0, 12.0
])


# Sample one time origin every 10 trajectory frames
origin_stride = 10


dt_ps = float(u.trajectory.dt)


if dt_ps <= 0:
     raise ValueError("Invalid trajectory time step.")

n_frames = len(u.trajectory)


print("Number of frames:", n_frames)
print("Trajectory time step:", dt_ps, "ps")
print("Number of water oxygen atoms:", len(water))



# ============================================================
# 2. CONVERT TIME INTERVALS INTO FRAME LAGS
# ============================================================


lag_frames = np.rint(
     requested_lags / dt_ps
).astype(int)


if np.any(lag_frames < 1):
     raise ValueError("All lag times must correspond to at least one frame.")


# Remove duplicate frame lags, if any
lag_frames = np.unique(lag_frames)





actual_lags = lag_frames * dt_ps


print("\nTime intervals used:")

for lag, time in zip(lag_frames, actual_lags):
    print(f"{lag:6d} frames : {time:.5f} ps")



# ============================================================
# 3. ACCUMULATORS FOR DISPLACEMENT MOMENTS
# ============================================================


sum_r2 = np.zeros(len(lag_frames), dtype=float)
sum_r4 = np.zeros(len(lag_frames), dtype=float)


n_displacements = np.zeros(
    len(lag_frames),
    dtype=np.int64
)



# ============================================================
# 4. NON-GAUSSIAN PARAMETER CALCULATION
# ============================================================


max_lag = int(np.max(lag_frames))


time_origins = range(
    0,
    n_frames - max_lag,
    origin_stride
)


for origin_count, frame0 in enumerate(time_origins, start=1):


    # --------------------------------------------------------
    # Initial configuration
    # --------------------------------------------------------


    ts0 = u.trajectory[frame0]


    box0 = ts0.dimensions.copy()


    water_positions_0 = water.positions.copy()


    protein_positions_0 = protein.positions.copy()


    # --------------------------------------------------------
    # Select hydration water at the initial time origin




    # --------------------------------------------------------


    distances = distance_array(
        water_positions_0,
        protein_positions_0,
        box=box0
    )


    minimum_distances = np.min(
        distances,
        axis=1
    )


    hydration_indices = np.where(
        minimum_distances <= hydration_cutoff
    )[0]


    if len(hydration_indices) == 0:
        continue


    initial_positions = water_positions_0[
        hydration_indices
    ].copy()


    # --------------------------------------------------------
    # Follow the same water molecules at each lag time
    # --------------------------------------------------------

    for j, lag in enumerate(lag_frames):


        ts = u.trajectory[frame0 + int(lag)]


        final_positions = water.positions[
            hydration_indices
        ].copy()


        # Displacements with periodic boundary correction
        displacement_vectors = (
            final_positions - initial_positions
        )


        displacement_vectors = minimize_vectors(
            displacement_vectors,
            ts.dimensions
        )


        displacement_squared = np.sum(
            displacement_vectors**2,
            axis=1




        )


        displacement_fourth = (
            displacement_squared**2
        )


        # Accumulate moments over all water displacements
        sum_r2[j] += np.sum(displacement_squared)


        sum_r4[j] += np.sum(displacement_fourth)


        n_displacements[j] += len(hydration_indices)


    if origin_count % 100 == 0:
        print(
            f"Processed {origin_count} time origins"
        )



# ============================================================
# 5. CALCULATE MOMENTS AND NON-GAUSSIAN PARAMETER
# ============================================================


valid = n_displacements > 0


msd = np.full(len(lag_frames), np.nan)


m4 = np.full(len(lag_frames), np.nan)

alpha2 = np.full(len(lag_frames), np.nan)


msd[valid] = (
    sum_r2[valid] / n_displacements[valid]
)


m4[valid] = (
    sum_r4[valid] / n_displacements[valid]
)


alpha2[valid] = (
    3.0 * m4[valid]
    / (5.0 * msd[valid]**2)
) - 1.0



# ============================================================
# 6. SAVE NUMERICAL DATA
# ============================================================





output = np.column_stack((
      actual_lags,
      msd,
      m4,
      alpha2,
      n_displacements
))


np.savetxt(
      "non_gaussian_parameter_pH3.dat",
      output,
      fmt=["%.6f", "%.8e", "%.8e", "%.8e", "%d"],
      header=(
           "Time(ps) MSD(A^2) M4(A^4) "
           "Alpha2 N_displacements"
      )
)


print("\nNon-Gaussian parameter calculation completed.")


print("Output: non_gaussian_parameter_pH3.dat")
