# Hydration-dynamics-and-heterogeneity
# Fixed-Protonation Explicit-Solvent Molecular Dynamics: pH dependent heterogeneous relaxation of water near lysozyme surface: Input scripts for pH = 3
## Run order

1. `python check_protonation.py 4LYT.solv10.mod0.parm7` (do this first, for every pH)
2. `python hbond_lifetime_pH3.py`
3. `python dipole_rotation_pH3.py`
4. `python gaussian_linear_fit_pH3.py`
5. `python non_gaussian_parameter_pH3.py`
6. `python plot_non_gaussian_parameter_pH3.py`


Keep `common.py` in the same folder. File names, `DT_PS`, the protein selection and
the 5 A shell are set there once. For another pH, change the file names in
`common.py`, `TAU_MAX_PS` in the hydrogen-bond script, and the pH labels.

Needs: MDAnalysis, NumPy, SciPy, Matplotlib, tqdm. `check_protonation.py` needs
ParmEd (included with AmberTools). `tleap_pH3.in` needs AMBER or AmberTools.


