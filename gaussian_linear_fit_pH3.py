import numpy as np
import matplotlib.pyplot as plt



# ============================================================
# 1. READ SELF VAN HOVE DATA
# ============================================================

def read_van_hove_data(filename):


      data = {}


      current_t = None
      r_values = []
      Gs_values = []


      with open(filename, "r") as f:


          for line in f:


              line = line.strip()


              if not line:
                   continue



              if line.startswith("# Time interval"):

                  if current_t is not None:


                      data[current_t] = (
                          np.array(r_values),
                          np.array(Gs_values)
                      )


                  current_t = float(
                      line.split(":")[1].split()[0]
                  )


                  r_values = []
                  Gs_values = []


              elif not line.startswith("#"):


                  values = line.split()


                  # Data format:
                  # Time(ps) Distance(Angstrom) Gs(Angstrom^-3)


                  if len(values) >= 3:


                      r_values.append(float(values[1]))
                      Gs_values.append(float(values[2]))

      if current_t is not None:


        data[current_t] = (
            np.array(r_values),
            np.array(Gs_values)
        )


      return data



# ============================================================
# 2. LEAST-SQUARES LINEAR FIT
# ============================================================


def fit_line(x, y):


    if len(x) < 3:
        return np.inf, None, None


    x = np.asarray(x)




     y = np.asarray(y)


     S = len(x)

     Sx = np.sum(x)
     Sy = np.sum(y)


     Sxx = np.sum(x * x)
     Sxy = np.sum(x * y)


     D = S * Sxx - Sx * Sx


     if D == 0:
           return np.inf, None, None


     a = (Sxx * Sy - Sx * Sxy) / D
     b = (S * Sxy - Sx * Sy) / D


     chisq = np.sum(
           (y - (a + b * x))**2
     )


     return chisq, a, b



# ============================================================
# 3. OPTIMAL GAUSSIAN-LINEAR CROSSOVER
# ============================================================

def find_best_rcutoff(
     r,
     Gs,
     rmin=0.1,
     rmax=None,
     step=0.02
):


     r = np.asarray(r)
     Gs = np.asarray(Gs)


     # Remove zero and very small numerical values
     mask = (
           np.isfinite(Gs)
           & (Gs > 1e-12)
           & np.isfinite(r)
     )


     r = r[mask]
     Gs = Gs[mask]




if len(r) < 10:
    return None, None, None

logG = np.log(Gs)


# Search the full physically sampled range rather than imposing a
# 1.5-A upper bound. The caller may supply rmax explicitly.
if rmax is None:
    rmax = float(np.max(r))
best_cut = None
best_params = None
min_chi = np.inf


for rc in np.arange(rmin, rmax, step):


    core = r <= rc
    tail = r > rc


    if np.sum(core) < 5 or np.sum(tail) < 5:
        continue


    # Gaussian core:
    # log Gs = a1 + b1*r^2


    x1 = r[core]**2
    y1 = logG[core]

    chi1, a1, b1 = fit_line(x1, y1)


    # Linear tail:
    # log Gs = a2 + b2*r


    x2 = r[tail]
    y2 = logG[tail]


    chi2, a2, b2 = fit_line(x2, y2)


    if a1 is None or a2 is None:
        continue


    chi_total = chi1 + chi2


    if chi_total < min_chi:


        min_chi = chi_total
        best_cut = rc


        best_params = (




                   a1, b1,
                   a2, b2
             )

     return best_cut, best_params, min_chi



# ============================================================
# 4. GAUSSIAN-LINEAR FITTING AND PLOTTING
# ============================================================


def plot_time_group(
     data,
     selected_times,
     title_name
):


     plt.figure(figsize=(6, 5), dpi=300)


     colors = [
         "red", "blue", "black",
         "magenta", "cyan", "green"
     ]


     markers = [
         "o", "s", "^", "D", "v", "P"
     ]


     fit_results = []

     for idx, t in enumerate(selected_times):


         if t not in data:


             print(f"Time interval {t} ps not found.")
             continue


         r, Gs = data[t]


         rc, params, chi = find_best_rcutoff(
             r,
             Gs
         )


         if params is None:


             print(f"Fit failed for {t} ps.")
             continue





a1, b1, a2, b2 = params


valid_all = np.isfinite(Gs) & (Gs > 1e-12) & np.isfinite(r)
r_valid = r[valid_all]
logG_valid = np.log(Gs[valid_all])
chi_single, a_single, b_single = fit_single_gaussian(r_valid, logG_valid)
n_valid = len(r_valid)
# AIC comparison for least-squares residuals (same observations).
eps = np.finfo(float).tiny
aic_single = n_valid*np.log(max(chi_single/n_valid, eps)) + 2*2
aic_piecewise = n_valid*np.log(max(chi/n_valid, eps)) + 2*4
print(f"Single-Gaussian chi-square = {chi_single:.6e}")
print(f"Delta AIC (piecewise - single Gaussian) = {aic_piecewise-aic_single:.4f}")


mask = (
    np.isfinite(Gs)
    & (Gs > 1e-12)
)


r = r[mask]
Gs = Gs[mask]


logG = np.log(Gs)


core = r <= rc
tail = r > rc


r_core = r[core]
r_tail = r[tail]


# Gaussian core
fit_core = a1 + b1 * r_core**2


# Linear tail
fit_tail = a2 + b2 * r_tail


# Gaussian continuation into tail
fit_gaussian_cont = (
    a1 + b1 * r_tail**2
)


col = colors[idx % len(colors)]
mark = markers[idx % len(markers)]


# Simulation data
plt.scatter(
    r,
    logG,
    s=65,




    marker=mark,
    facecolors="none",
    edgecolors=col,
    alpha=0.8,
    label=f"{t:g} ps"
)


# Gaussian core fit
plt.plot(
    r_core,
    fit_core,
    color=col,
    linewidth=1.8
)


# Linear tail fit
plt.plot(
    r_tail,
    fit_tail,
    color=col,
    linestyle="-",
    linewidth=1.8
)


# Gaussian continuation
plt.plot(
    r_tail,
    fit_gaussian_cont,
    color=col,
    linestyle="--",
    linewidth=1.8
)


fit_results.append(
    (t, rc, a1, b1, a2, b2, chi)
)


print(f"\nTime interval = {t:g} ps")
print(f"Optimal r_cut = {rc:.4f} Angstrom")


print(
    f"Gaussian core: "
    f"logGs = {a1:.5f} + {b1:.5f} r^2"
)


print(
    f"Linear tail: "
    f"logGs = {a2:.5f} + {b2:.5f} r"
)




    print(f"Combined residual = {chi:.6e}")

# ========================================================
# PLOT FORMATTING
# ========================================================


ax = plt.gca()


for spine in ax.spines.values():
    spine.set_linewidth(1.8)


plt.xlabel(
    r"$r\ (\mathrm{\AA})$",
    fontsize=17
)


plt.ylabel(
    r"$\log G_s(r,t)$",
    fontsize=17
)


plt.xticks(fontsize=13)
plt.yticks(fontsize=13)


plt.xlim(0, 10)
plt.ylim(-10, 5)

plt.text(
    0.05,
    0.95,
    r"$\mathrm{pH}=3$",
    transform=ax.transAxes,
    fontsize=15,
    verticalalignment="top"
)


plt.legend(
    fontsize=10,
    frameon=False,
    ncol=2
)


plt.tick_params(
    axis="both",
    which="both",
    direction="in",
    top=True,
    right=True




    )


    plt.minorticks_on()

    plt.tight_layout()


    plt.savefig(
          "gaussian_linear_fit_pH3.png",
          dpi=600,
          bbox_inches="tight"
    )


    plt.show()


    return fit_results



# ============================================================
# 5. MAIN ANALYSIS
# ============================================================


filename = "self_van_hove_hydration_pH3.dat"


data = read_van_hove_data(filename)


# Selected time intervals in ps
selected_times = [
    2.0,
    4.0,
    6.0,
    8.0,
    10.0,
    12.0
]


fit_results = plot_time_group(
    data,
    selected_times,
    "Gaussian-linear analysis"
)



# ============================================================
# 6. SAVE FIT PARAMETERS
# ============================================================


with open(
    "gaussian_linear_fit_parameters_pH3.dat",
    "w"




) as f:


      f.write(
          "# Gaussian-linear fitting parameters at pH 3\n"
      )


      f.write(
           "# Time(ps) r_cut(A) a1 b1 a2 b2 Chi_squared\n"
      )


      for result in fit_results:


           f.write(
               "{:.5f} {:.6f} {:.8f} {:.8f} "
               "{:.8f} {:.8f} {:.8e}\n".format(
                    *result
               )
           )


print("\nGaussian-linear fitting completed.")
