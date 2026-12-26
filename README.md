# Validation of the incompressible flow solver

These five codes test the finite-volume method used in the cough DNS (`cough-euler-lagrange-dns`) on flows with known answers. They use the same building blocks:

- a staggered grid: pressure at the cell centres, each velocity component on the faces normal to it;
- central differences for diffusion;
- skew-symmetric central differences for convection on the interior cells;
- a projection method: the momentum equations are solved first, then a pressure Poisson equation makes the velocity divergence free.

Each code checks itself at the end of the file, against an exact solution, a published table, or an exact property of the flow, and saves a figure of the comparison. The figures of the runs reported below are in `figures/`. No digitised curves are used: the published values are the numbers in the tables of the papers.

| Code | Flow | Checked against | Result at its defaults |
|---|---|---|---|
| `driven_cavity_2D_CN.py` | 2D lid-driven cavity, Re = 100 | Ghia, Ghia & Shin (1982), Tables I and II | 40 × 40: max difference 0.0093 (u), 0.0125 (v) |
| `Taylor_Green_2D_CN.py` | 2D Taylor–Green vortex | exact solution | 40 × 40, t = 1: rms error 4.7e-3 (u), 5.1e-3 (v) |
| `Taylor_Green_3D.py` | 3D Taylor–Green vortex, Re = 1600 | energy balance; Brachet et al. (1983) | see the table below |
| `driven_cavity_3D.py` | 3D lid-driven cubic cavity | symmetry; Albensoeder & Kuhlmann (2005), Re = 1000 | 25 cells per side: max difference 0.16 (u), 0.10 (v); symmetry to round-off |
| `channel_flow.py` | 3D square duct, Re = 20 | exact fully developed duct profile (Shah & London 1978) | u_max/u_mean 2.073 (exact on the same cells 2.094); rms error 0.008 |

## The codes

### `driven_cavity_2D_CN.py`
Lid-driven square cavity.
- **Time:** Crank–Nicolson on the interior cells. Each momentum equation is iterated within the step until the change is below 1e-5. The cells next to the walls use implicit Euler, as in the cough DNS.
- **Pressure:** incremental projection, with the Poisson equation solved directly.
- **Run:** from rest to t = 25, which is steady at Re = 100.
- **Check:** u on the vertical centreline and v on the horizontal centreline, compared with Ghia et al. at their tabulated points.

![2D cavity against Ghia et al.](figures/cavity_2D_Ghia.png)

### `Taylor_Green_2D_CN.py`
The same solver, with the walls and the lid replaced by the exact Taylor–Green velocities on the boundary of the box [0, 1.5π]².
- **Exact solution:** u = −cos x sin y F(t), v = sin x cos y F(t), with F = exp(−2νt).
- **Check:** at the end the error against the exact field is printed, as rms and max. The figure shows u along the line x = π and v along the line y = π at t = 1.

![2D Taylor-Green against the exact solution](figures/TGV_2D_exact.png)

### `Taylor_Green_3D.py`
The classic 3D Taylor–Green vortex at Re = 1600.
- **Domain:** the box [0, π]³ with free-slip walls. These are the symmetry planes of the periodic box [0, 2π]³, so 128 cells per side here equal 256 per side for the full vortex.
- **Method:** explicit time stepping with Δt = 0.001 to t = 20. The pressure equation is solved by red–black SOR (ω = 1.95), and the loops run in Numba.
- **No exact solution.** The vortex stretches and breaks down, so the code checks energy instead:
  - the dissipation at t = 0 must equal the exact value 3ν/4;
  - the energy lost per unit time, −dE/dt, must equal the resolved dissipation ε = 2ν⟨S:S⟩ throughout the run; the gap is the part of the loss the grid does not resolve;
  - the time of peak dissipation is compared with the values given in the text of Brachet et al. (1983): about 7 at Re = 200 and about 9 at Re = 3000, with ε near 0.01.

Results on 128 cells per side, at the Reynolds numbers run:

| Re | Δt | time of peak | Brachet | peak −dE/dt | peak ε | gap at peak | gap over 0–20 | h/η at peak |
|---|---|---|---|---|---|---|---|---|
| 100 | 0.001 | 4.87 | – | 0.01298 | 0.01296 | 0.2 % | 0.1 % | 0.26 |
| 200 | 0.001 | 5.99 | ~7 | 0.01280 | 0.01274 | 0.4 % | 0.3 % | 0.44 |
| 400 | 0.001 | 6.64 | – | 0.01096 | 0.01087 | 0.8 % | 0.7 % | 0.71 |
| 800 | 0.001 | 8.41 | – | 0.01163 | 0.01139 | 2.1 % | 1.8 % | 1.21 |
| 1600 | 0.001 | 9.03 | – | 0.01238 | 0.01158 | 6.4 % | 4.7 % | 2.07 |
| 3000 | 0.0005 | 8.98 | ~9 | 0.01375 | 0.01155 | 16.2 % | 11.8 % | 3.41 |

The gap grows with Re as the grid spacing h becomes larger than the Kolmogorov length η. At Re = 1600, h is about 2η and 6 % of the loss at the peak is not resolved.

The dissipation against time at all six Reynolds numbers, the same kind of plot as figure 7 of Brachet et al. (solid: −dE/dt, dashed: ε). The curves are plotted from `TGV_history.npz`, which the code writes with E and ε at every step. The code itself plots one run, `TGV_dissipation.png`.

![3D Taylor-Green dissipation at six Reynolds numbers](figures/TGV_3D_dissipation_Re.png)

### `driven_cavity_3D.py`
Lid-driven cubic cavity.
- **Method:** explicit Euler in time. Skew-symmetric central convection on the interior cells. The cells next to the walls carry only the diffusion normal to the wall. Projection with the Poisson matrix factorised once.
- **Checks:**
  - **Symmetry about the mid-span.** u and v must be even and w odd. This holds to round-off (about 1e-16).
  - **Albensoeder & Kuhlmann (2005), Tables 5 and 6.** u on the vertical centreline and v on the horizontal centreline of the mid-span plane, at Ghia's points. Their tables are for Re = 1000, so this comparison needs `viscosity = 0.00025` and a run to steady state. The file as saved (Re = 125, t = 1) is a short test run.

Results of a run at Re = 1000 on 25 cells per side. The file was changed for it to `viscosity = 0.00025`, `delta_t = 0.0004` and 25 000 steps (to t = 10), with the contour plots every 5000 steps instead of 25:
- The flow is close to steady but not fully: the velocity still changes by about 3e-3 per unit time.
- u on the vertical centreline: max difference 0.16, rms 0.078.
- v on the horizontal centreline: max difference 0.10, rms 0.056.
- The minimum of u is −0.223 here and −0.273 in Albensoeder & Kuhlmann.
- Symmetry about the mid-span holds to 8e-16, and the divergence after the projection is 2e-15.

The shape of both profiles is right, but 25 cells per side is too coarse for Re = 1000. The layers along the walls are about L/√Re ≈ 0.03 thick at this Reynolds number, less than one cell (Δx = 0.04). A close match needs a finer grid.

![3D cavity against Albensoeder & Kuhlmann](figures/cavity_3D_AK.png)

### `channel_flow.py`
Developing flow in a square duct, the inflow and outflow case of the solver.
- **Domain:** a duct of side 0.2 and length 1.0, with 200 × 40 × 40 cells. A uniform velocity of 1 enters at x = 0, and the outlet at x = 1 has zero gradient. With ν = 0.01 the Reynolds number on the duct side is 20.
- **Method:** explicit Euler in time, the skew-symmetric central convection of the DNS on the interior cells, and a projection with the Poisson matrix factorised once. The loops run in Numba.
- **Check:** at x/L = 0.75, well past the entrance length, the cross-section is compared with the exact fully developed profile. That is the series solution in Shah & London (1978), divided by its mean so that it has the same flow rate as the inlet.

Results of a run to t = 3 (15 000 steps):
- u_max/u_mean = 2.073. The exact profile gives 2.094 on the same cells and 2.0963 as a continuous profile.
- Over the cross-section the max error is 0.021 and the rms error 0.008.
- The divergence after the projection is 3e-13.
- The profile is symmetric about both centre planes to 1e-3.

The profile across the duct at x/L = 0.75, and the centreline velocity along the duct:

![duct profile](figures/duct_profile.png)
![duct centreline](figures/duct_centreline.png)

## Running

```
python driven_cavity_2D_CN.py
python Taylor_Green_2D_CN.py
python Taylor_Green_3D.py
python driven_cavity_3D.py
python channel_flow.py
```

The 2D codes take a few minutes. `Taylor_Green_3D.py` at 128 cells per side takes about 5 hours on one CPU.

## Requirements

Python 3 with NumPy, SciPy, Matplotlib and Numba.

## References

- U. Ghia, K. N. Ghia, C. T. Shin, *J. Comput. Phys.* 48 (1982) 387–411.
- M. E. Brachet et al., *J. Fluid Mech.* 130 (1983) 411–452.
- S. Albensoeder, H. C. Kuhlmann, *J. Comput. Phys.* 206 (2005) 536–558.
- R. K. Shah, A. L. London, *Laminar Flow Forced Convection in Ducts*, Academic Press (1978).

## License

MIT, see `LICENSE`.
