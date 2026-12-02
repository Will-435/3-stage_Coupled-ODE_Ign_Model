"""
Figures for the 'race against time' explanation of the ln(V + 1) velocity term.

  fig_race.pdf                 the race: time available vs ignition delay
  fig_ignition_temperature.pdf ignition temperature vs V and vs ln V
  fig_jp4_velocity.pdf         JP-4 stream data with 50% lines (V vs ln(V+1) models)

Figures 1-2 use ILLUSTRATIVE settings: heated length 22.5 in, ignition at
1200 F at 1 ft/s, and every +50 F halves the ignition delay.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf

DATA_FILE = "Appendix_A_Hot_Surface_Ignition_Data.xlsx"

# ------------------------------------------------------------------
# Graph format
# ------------------------------------------------------------------
PLOT_WIDTH_INCHES = 12
PLOT_HEIGHT_INCHES = 9
PLOT_DPI = 150
PC_1_COLOUR = "red"
PC_2_COLOUR = "green"
PC_3_COLOUR = "blue"
FREEZE_LINE_COLOUR = "black"

FIGSIZE = (PLOT_WIDTH_INCHES, PLOT_HEIGHT_INCHES)
FIRE = PC_1_COLOUR            # fire points, ignition-delay lines
MODEL = PC_2_COLOUR           # ln(V+1) model lines
NOFIRE = PC_3_COLOUR          # no-fire points and region
INK = FREEZE_LINE_COLOUR      # main reference lines, markers, plain-V model

plt.rcParams.update({"figure.dpi": PLOT_DPI, "savefig.dpi": PLOT_DPI})

# ------------------------------------------------------------------
# Illustrative physics
# ------------------------------------------------------------------
L = 22.5 / 12                       # heated length (ft)
T_REF, V_REF, STEP = 1200.0, 1.0, 50.0
DELAY_REF = L / V_REF               # delay at T_REF equals time available at V_REF

def t_avail(v):                     # Step 1: time available = L / V
    return L / v

def delay(T):                       # Step 2: every +STEP halves the delay
    return DELAY_REF * 0.5 ** ((T - T_REF) / STEP)

def T_ign(v):                       # Step 3: where the two times are equal
    return T_REF + STEP * np.log2(v / V_REF)

B = STEP / np.log(2)                # Step 5: ln(V+1) version, matched at 8 ft/s
A1 = T_ign(8.0) - B * np.log(9.0)
def T_ign_plus1(v):
    return A1 + B * np.log(v + 1)

# ------------------------------------------------------------------
# Figure 1: the race
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=FIGSIZE)
v = np.logspace(np.log2(0.5), np.log2(16), 300, base=2)
ax.fill_between(v, 1e-3, t_avail(v), color=FIRE, alpha=0.08)
ax.fill_between(v, t_avail(v), 1e3, color=NOFIRE, alpha=0.06)
ax.plot(v, t_avail(v), color=INK, lw=2.4, label=r"time available, $t = L/V$")
for k, ls in zip(range(4), ["-", "--", "-.", ":"]):
    T = T_REF + k * STEP
    ax.axhline(delay(T), color=FIRE, lw=1.6, ls=ls)
    ax.plot(2 ** k, delay(T), "o", color=INK, ms=6, zorder=5)
    ax.text(16.5, delay(T), f"delay at {T:.0f}°F", va="center", color=FIRE)
ax.set_xscale("log", base=2)
ax.set_yscale("log", base=2)
ax.set_xticks([0.5, 1, 2, 4, 8, 16])
ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
yt = [delay(T_REF + k * STEP) for k in range(-1, 5)]
ax.set_yticks(yt)
ax.set_yticklabels([f"{y:.2f}" for y in yt])
ax.minorticks_off()
ax.set_xlim(0.5, 16)
ax.set_ylim(delay(T_REF + 4.3 * STEP), delay(T_REF - 1.3 * STEP))
ax.text(0.62, delay(T_REF + 3.4 * STEP),
        "FIRE\n(delay shorter than\ntime available)",
        color=FIRE, weight="bold", va="center")
ax.text(5.0, delay(T_REF - 0.8 * STEP), "NO FIRE",
        color=NOFIRE, weight="bold", va="center")
ax.set_xlabel("Air velocity, $V$ (ft/s, log scale)")
ax.set_ylabel("Time (s, log scale)")
ax.legend(loc="lower left", frameon=False)
plt.tight_layout()
plt.subplots_adjust(right=0.85)
plt.savefig("fig_race.pdf")
plt.savefig("fig_race.png", dpi=PLOT_DPI)
plt.close()

# ------------------------------------------------------------------
# Figure 2: ignition temperature vs V (curve) and vs ln V (straight line)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
pts = [1, 2, 4, 8]

ax = axes[0]
v = np.linspace(0.3, 10, 300)
v0 = np.linspace(0, 10, 300)
ax.plot(v, T_ign(v), color=INK, lw=2.2, label=r"physics: $a + b\ln V$")
ax.plot(v0, T_ign_plus1(v0), color=MODEL, lw=2, ls="--",
        label=r"model: $a + b\ln(V+1)$")
for i, p in enumerate(pts):
    ax.plot(p, T_ign(p), "o", color=INK, ms=6, zorder=5)
    if i:
        ax.annotate("", xy=(p, T_ign(p)),
                    xytext=(pts[i - 1], T_ign(pts[i - 1])),
                    arrowprops=dict(arrowstyle="->", color="grey", lw=1))
        ax.text((p + pts[i - 1]) / 2, (T_ign(p) + T_ign(pts[i - 1])) / 2 + 12,
                "+50°F", ha="center", color="grey")
ax.set_xlabel("Air velocity, $V$ (ft/s)")
ax.set_ylabel("Ignition temperature (°F)")
ax.set_title("(a) Against velocity")
ax.legend(frameon=False, loc="lower right")

ax = axes[1]
ax.plot(np.log(v), T_ign(v), color=INK, lw=2.2)
for p in pts:
    ax.plot(np.log(p), T_ign(p), "o", color=INK, ms=6, zorder=5)
    ax.annotate(f"{p} ft/s", (np.log(p), T_ign(p)),
                textcoords="offset points", xytext=(8, -12))
ax.set_xticks([np.log(p) for p in pts])
ax.set_xticklabels(["0", "0.69", "1.39", "2.08"])
ax.set_xlabel(r"$\ln V$  (each doubling adds 0.69)")
ax.set_ylabel("Ignition temperature (°F)")
ax.set_title(r"(b) Against $\ln V$: a straight line")
plt.tight_layout()
plt.savefig("fig_ignition_temperature.pdf")
plt.savefig("fig_ignition_temperature.png", dpi=PLOT_DPI)
plt.close()

# ------------------------------------------------------------------
# Figure 3: JP-4 stream data, 50% lines from V and ln(V+1) models
# ------------------------------------------------------------------
df = pd.read_excel(DATA_FILE, sheet_name="data", dtype={"fuel": str})
df["fire"] = (df["fire_ignite"] == "F").astype(int)
g = df[(df.test_article == "high realism") & (df.fuel == "JP-4")
       & (df.release_method == "stream")].copy()
g["V"] = g["vent_air_velocity_ftps"]
g["lnV"] = np.log(g["V"] + 1)

fam = sm.families.Binomial()
mV = smf.glm("fire ~ duct_temp_f + V", data=g, family=fam).fit()
mL = smf.glm("fire ~ duct_temp_f + lnV", data=g, family=fam).fit()

fig, ax = plt.subplots(figsize=FIGSIZE)
rng = np.random.default_rng(1)
jit = rng.uniform(-0.12, 0.12, len(g))      # small sideways jitter so points don't overlap
for val, col, lab, mk in [(0, NOFIRE, "no fire", "o"), (1, FIRE, "fire", "^")]:
    s = (g["fire"] == val).values
    ax.scatter(g["V"].values[s] + jit[s], g["duct_temp_f"].values[s], s=18,
               color=col, alpha=0.55, marker=mk, label=lab, edgecolors="none")
vv = np.linspace(0, g["V"].max(), 200)
pV, pL = mV.params, mL.params
ax.plot(vv, -(pV["Intercept"] + pV["V"] * vv) / pV["duct_temp_f"],
        color=INK, lw=2, label=f"50% line, plain $V$ (AIC {mV.aic:.1f})")
ax.plot(vv, -(pL["Intercept"] + pL["lnV"] * np.log(vv + 1)) / pL["duct_temp_f"],
        color=MODEL, lw=2, ls="--",
        label=f"50% line, $\\ln(V+1)$ (AIC {mL.aic:.1f})")
ax.set_xlabel("Air velocity, $V$ (ft/s)")
ax.set_ylabel("Duct temperature (°F)")
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.savefig("fig_jp4_velocity.pdf")
plt.savefig("fig_jp4_velocity.png", dpi=PLOT_DPI)
plt.close()

print("AIC plain V:", round(mV.aic, 1), "  AIC ln(V+1):", round(mL.aic, 1))