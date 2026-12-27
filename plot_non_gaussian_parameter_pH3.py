import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Read data
# ------------------------------------------------------------


data = np.loadtxt(
      "non_gaussian_parameter_pH3.dat"
)


time = data[:, 0]
alpha2 = data[:, 3]


# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------


plt.figure(figsize=(6, 5), dpi=300)

plt.plot(
      time,



    alpha2,
    marker="o",
    markersize=6,
    linewidth=1.8,
    color="black",
    markerfacecolor="white",
    markeredgewidth=1.5
)


plt.axhline(
    0.0,
    color="gray",
    linestyle="--",
    linewidth=1.2
)


ax = plt.gca()


for spine in ax.spines.values():
    spine.set_linewidth(1.6)


plt.xlabel(
    r"$t\ (\mathrm{ps})$",
    fontsize=17
)


plt.ylabel(
    r"$\alpha_2(t)$",
    fontsize=17
)


plt.text(
    0.05,
    0.95,
    r"$\mathrm{pH}=3$",
    transform=ax.transAxes,
    fontsize=15,
    verticalalignment="top"
)


plt.tick_params(
    axis="both",
    which="both",
    direction="in",
    top=True,
    right=True,
    labelsize=13
)





plt.minorticks_on()


plt.tight_layout()

plt.savefig(
      "non_gaussian_parameter_pH3.png",
      dpi=600,
      bbox_inches="tight"
)


plt.show()
