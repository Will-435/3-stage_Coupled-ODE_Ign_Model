# Monte Carlo ignition rig

A virtual rig. A leak sprays fuel droplets towards a hot surface of height $h$ at a distance $x$. A flat, smooth floor runs from the leak to the base of the surface. Each droplet follows a random (Brownian) flow path, sliding along the floor if it lands on it, and ODE3 decides whether each droplet that reaches the surface ignites. Enter the test conditions, run, and see:
- how many droplets ignited
- the probability that the leak event ignites
- the flow lines, coloured by outcome:
  - **red**: hit and ignited
  - **blue**: hit, did not ignite
  - **dashed grey**: missed

## Run it

Open `index.html` in a browser (double-click it). Everything runs locally in JavaScript, with no server and no internet.

The dashboard runs once on opening. Change the inputs and press **Run simulation**. Hover over a flow line to light it up green and see that droplet's details: diameter, flight time, path (direct or along the floor), temperature, route at the wall, MHSIT and ignition probability. Hover over the histogram bars for their counts. The Theme button switches between light and dark.

## Inputs

| Input | Default | Where the default comes from |
|---|---|---|
| Air velocity | 1.22 m/s (4 ft/s) | Johnson et al. (1988) Table 11 spray analysis |
| Air pressure | 99.3 kPa (14.4 psia) | Johnson test conditions |
| Air temperature | 48.9 °C (120 °F) | Johnson test conditions |
| Initial fluid temperature | 20 °C | All of Johnson's tests |
| Hot surface temperature | 650 °C | Inside the range of Johnson's location-5 trials (580–740 °C) |
| Fuel | JP-4 | JP-4 or JP-8, the only fuels with kinetics |
| Leak to surface distance $x$ | 0.305 m (12 in) | Johnson Table 11: nozzle 1 ft from the duct |
| Hot surface height $h$ | 0.10 m | Assumed, about a 4 in duct |
| Leak height above the floor | 0.05 m | Assumed, level with the middle of the surface |
| Floor | Fixed at the surface base (0 m) | Flat and smooth, from the leak to the surface |
| Longest flight | Fixed at 10 s | Each droplet is followed for at most 10 s |
| Launch speed | 32 m/s | Johnson Table 11: initial droplet Reynolds number 89 for a 48 µm JP-4 droplet |
| Spray fan half-angle | 26.6° | Johnson: Wagner 621 flat spray nozzle, 6 in fan half-width at 12 in |
| Size distribution | Rosin–Rammler, $a = 0.4$, $b = 2.0$ | DNV (2023), below |
| Sauter mean diameter | 48 µm (JP-4), 54 µm (JP-8) | Johnson Table 11 (Wagner 621 nozzle, 0.021 in, 8 cc/s, 117 psig) |
| Log-normal spread $G$ | 1.85 | DNV (2023), quoting the CCPS RELEASE book (1.8 to 1.9) |
| Turbulence intensity $I$ | 0.10 | Assumed, typical of duct flow |
| Eddy length scale $\ell$ | 0.01 m | Assumed |
| Ignition draw | Each droplet independently | See "Probabilities" |
| Droplets | 2000 | Each one is a parcel carrying an equal volume of fuel |

## Droplet sizes: where the spread comes from

- **Mean size.** Johnson, Roth and Moussa (1988), AFWAL-TR-88-2101, Table 11 (PDF p. 122) gives Sauter mean diameters of 48 µm for JP-4 and 54 µm for JP-8. This is the same report and rig as our data. Its spray analysis also says these droplets "decelerate quickly before reaching the duct and then are entrained by the ventilation air", which the rig reproduces (they slow down within a few centimetres).
- **Spread (default).** DNV, *Phast Droplet Size: Theory and Validation* (December 2023), Section 2.4.3. The volume fraction of droplets smaller than $D$ is

$$
v(D) = 1 - \exp\!\left[-a_{RR}\left(\frac{D}{D_{32}}\right)^{b_{RR}}\right], \qquad a_{RR} = 0.4,\ b_{RR} = 2.00 \text{ for mechanical (non-flashing) break-up}
$$

  This is the droplet modelling Joint Industry Project's Phase III correlation, fitted to water and cyclohexane jets. DNV found it "provided the best overall prediction of the initial droplet size". Our fuels are released below their boiling points, so they break up mechanically.
- **Spread (alternative).** The same DNV document, Section 2.4.2, quotes the CCPS RELEASE book: $\ln(D/D_m)$ is normal with spread $\ln G$, with $G$ = 1.8 to 1.9. The rig takes it as volume-weighted, with its median set so that its Sauter mean equals the input.
- **Sampling.** Each simulated droplet is a parcel carrying an equal volume of fuel, drawn from the volume distribution. So the counts are shares of the leaked fuel. Drawing by number instead would be dominated by the tiny droplets the Rosin–Rammler form puts below a few microns. Diameters are kept between 2 µm and 3 mm.

DNV document: <https://mysoftware.dnv.com/download/public/phast/technical_documentation/05_dispersion/udm/thermodynamics/Droplet%20size%20Model%20Theory_Validation.pdf>

## Physics

**Flight.** The rig is 2D: $x$ is along the air flow, $y$ is height above the floor. Each parcel starts at the leak with the launch speed, at a random angle inside the fan. Every time step $\Delta t$ (0.25 ms for the first 20 ms, then 2 ms):

$$
\tau = \frac{\rho_l D^2}{18\mu_a}\,\frac{1}{1 + 0.15\,\mathrm{Re}^{0.687}}, \qquad \mathbf{v}_\infty = (U,\ -g\tau)
$$

$$
\mathbf{v} \leftarrow \mathbf{v}_\infty + (\mathbf{v} - \mathbf{v}_\infty)\,e^{-\Delta t/\tau}, \qquad
\mathbf{x} \leftarrow \mathbf{x} + \mathbf{v}_\infty\Delta t + (\mathbf{v} - \mathbf{v}_\infty)\,\tau\,(1 - e^{-\Delta t/\tau}) + \sqrt{2K\Delta t}\;\boldsymbol{\xi}
$$

- **Drag.** Stokes drag with the Schiller–Naumann correction. The velocity update is exact over each step, so the short early steps follow the fast deceleration.
- **Random step.** $\boldsymbol{\xi}$ is a pair of independent standard normals: a Brownian (Wiener) step.
- **Diffusivity.** $K = I\,U_{\mathrm{eff}}\,\ell/(1 + \mathrm{St}) + k_B T/(3\pi\mu_a D)$, with $U_{\mathrm{eff}} = \max(U, 0.1\ \mathrm{m/s})$ and Stokes number $\mathrm{St} = \tau U_{\mathrm{eff}}/\ell$. The second term is true molecular Brownian motion. It is about $10^{-11}$ m²/s for a 50 µm droplet, far too small to matter. So the random walk in practice stands for turbulent eddy dispersion, damped for heavy droplets that do not follow the eddies.
- **Temperature.** The droplet heats or cools towards the air by Newton's law of cooling. The rate is $k_{ad} = 3h_{ad}/(\rho_l c_l D)$, with $h_{ad}$ from Ranz–Marshall at its speed relative to the air. The temperature is capped at the boiling point.
- **In-flight evaporation.** By the $d^2$-law, only when the air is above the boiling point. With cooler air it is neglected.
- **Floor.** A flat, smooth floor at $y = 0$, level with the base of the hot surface, so nothing passes underneath. A parcel that touches it stays on it and slides towards the surface. Its speed relaxes to the air speed by the same drag law, $v_x \leftarrow U + (v_x - U)\,e^{-\Delta t/\tau}$, with no friction (smooth) and no random step (eddies are damped at a wall). It reaches the surface at its base. In still air nothing pushes it, so it stops where it lands.
- **Outcomes.** A parcel **hits** if it reaches $x$ below height $h$, flying or sliding along the floor. Otherwise it **misses**: it passed over the surface, stopped on the floor (still air), was still airborne after 10 s, or evaporated in flight.

**Ignition: ODE3.** `js/model.js` is a line-by-line port of `../../final_model/ODE3/ode3_model.py` with its default log1p gas time. Each fuel uses its own ODE3 fit (`js/params.js`, written by `export_params.py`). A parcel that hits takes one of two routes:
- **Spray route.** It would evaporate in the hot layer next to the wall faster than the gas time $t_g$. The gas starts at the air temperature, and Zu's induction clock runs from the end of evaporation to $t_g$. MHSIT $= T_{\mathrm{chem}}$.
- **Drop route.** Otherwise it lands. It must reach its boiling point before air removes it (the film gate), then the gas starts at the boiling point. MHSIT $= \max(T_{\mathrm{film}}, T_{\mathrm{chem}})$.

Its probability of igniting is $P = \Phi((T_s - \mathrm{MHSIT})/\sigma)$.

**Probabilities.**
- **Leak event ignites** (the headline): $\Phi((T_s - \min_i \mathrm{MHSIT}_i)/\sigma)$, the probability for the most ignitable droplet. This matches how ODE3 was fitted, one probability per trial. Any ignition counts as failure.
- **Droplets ignited:** a draw for each droplet that hits. "Each droplet independently" draws every droplet separately. "One draw for the whole leak" uses a single scatter draw, so droplets ignite together. The expected number is $\sum_i P_i$.

## Checks

- `node test/parity.js` compares the JavaScript port with ODE3 itself on 48 cases: drops and sprays, both fuels, random conditions. Worst relative difference: $2 \times 10^{-15}$.
- `../../venv/bin/python export_params.py` refreshes `js/params.js` and the reference cases whenever ODE3 is refitted.

## Limits

- **Extrapolation.** ODE3 was fitted to 10 s, 2 ml/s streams at Johnson's location 5. Using it droplet by droplet, and for sprays, goes beyond that fit. The JP-8 fit has a large scatter ($\sigma$ = 62 K).
- **No flammability check.** A single small droplet's vapour may never reach a flammable concentration, and the rig does not check this. This is the open "flammable-range check" in the model notes.
- **Diameter barely affects ignition.** Spray droplets evaporate in milliseconds, much faster than the 0.6–0.9 s gas time. So their MHSIT hardly depends on diameter. Diameter mainly decides whether a droplet reaches the surface.
- **Dispersion inputs are assumed.** The turbulence intensity and eddy length are modelling choices, not measurements. The ventilation is uniform, with no wake behind or around the surface. The rig is 2D.
- **The floor is idealised.** Sliding drops are pushed at the full air speed with no friction, which is an upper bound. Real drops sit in the floor's slower boundary layer and may wet the floor and spread.
- **Unvalidated.** The flight model has not been compared with measured trajectories. Johnson's Table 11 deceleration (6–8 cm in about 2 ms) is the only check: the rig shows similar behaviour.
- **Scrutiny checklist.** The checks in `../../final_model/ODE3/SCRUTINY_CHECKLIST.md` (whether the log1p gas time is genuinely better) apply here too.

## Files

| File | Contents |
|---|---|
| `index.html`, `css/styles.css` | Dashboard |
| `js/app.js` | Inputs, drawing (flow lines, histogram, tables), hover |
| `js/sim.js` | Monte Carlo flight, floor sliding and outcomes |
| `js/model.js` | ODE3 port: MHSIT and ignition probability for one droplet |
| `js/params.js` | ODE3 fits, kinetics, fuel properties, constants (generated) |
| `export_params.py` | Writes `js/params.js` and `test/reference_cases.json` from ODE3 |
| `test/parity.js` | JavaScript against ODE3 |

## References

- Johnson, A. M., Roth, A. J. and Moussa, N. A. (1988). *Hot Surface Ignition Tests of Aircraft Fluids*. AFWAL-TR-88-2101. Table 11 and Section 5.1.
- DNV (2023). *Phast Droplet Size: Theory and Validation*. Sections 2.4.2 and 2.4.3. Link above.
- CCPS (1999). *RELEASE: A Model with Data to Predict Aerosol Rainout in Accidental Releases*. AIChE. Cited through DNV (2023), not read directly.
- Schiller, L. and Naumann, A. (1933), drag. Ranz, W. E. and Marshall, W. R. (1952), droplet heat transfer.
