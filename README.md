# Interaction-Aware Predictive CBF for Emergency Lane Change

A research implementation of an **Interaction-Aware Predictive Control Barrier Function (CBF)** applied to emergency lane changes on a two-lane highway. The ego vehicle (EV) must merge into the adjacent lane to avoid a static obstacle (a moose) while navigating around a surrounding vehicle (SV) already occupying the target lane.

The central challenge is that standard CBF formulations treat the SV as an exogenous agent with no awareness of the merging EV. This work models the EV–SV interaction explicitly: the SV runs a Predictive IDM (P-IDM) that anticipates the EV's lane change and decelerates cooperatively. The resulting **velocity-aware barrier** captures the SV's predicted braking response, producing a less conservative safety constraint and enabling feasible merge maneuvers in scenarios where a constant-velocity CBF fails.

---

## Features

- **Joint EV–SV dynamics model** — bicycle model for the EV paired with P-IDM for the SV; both propagated simultaneously over a finite prediction horizon
- **Nonlinear rollout** — N-step Euler integration of the full joint dynamics instead of linear extrapolation, so the SV's accumulated braking enters the barrier correctly
- **Worst-case horizon evaluation** — scans all rollout steps and selects the most dangerous predicted moment (k* = argmin H_k), approximating the M* criterion from Breeden & Panagou (2022)
- **Velocity-aware barrier** — barrier H evaluated at predicted positions includes a dH/dv_s coupling term that is non-zero only when joint interaction is modelled, making proposed and baseline constraints structurally different
- **Three controller variants** compared side-by-side:
  - *Baseline* — exogenous constant-velocity SV model, standard CBF
  - *Proposed (nominal)* — interaction-aware P-IDM joint model
  - *Proposed (robust)* — adds an observer-based disturbance correction (Das & Burdick, 2022) for online IDM mismatch compensation
- **Model-mismatch robustness test** — CBF uses a fixed "normal" IDM internally while the true SV drives conservatively or aggressively; quantifies how much margin the robust variant recovers
- **Publication-ready figures** — MATLAB script generates EPS plots with vehicle trajectory snapshots and ellipse obstacle overlays

---

## Project Structure

```
.
├── run_cbf_comparison.py       # Compare baseline / nominal / robust CBF controllers
├── run_sv_mismatch.py          # Robustness test under SV model mismatch
├── plot_results.m              # MATLAB script for publication-quality figures
├── setup.py
├── highway_env_LC/
│   ├── __init__.py             # Gymnasium environment registration
│   └── envs/
│       ├── __init__.py
│       └── lane_change_env.py  # Core CBF environment (LaneChangeTestEnv)
└── data/
    ├── log_data/               # Simulation output: CSV trajectories & diagnostics
    └── sv_styles/              # IDM parameter presets (conservative / normal / aggressive)
```

---

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/your-username/Interaction-aware_PredictiveCBF_IDM.git
cd Interaction-aware_PredictiveCBF_IDM

# Install the custom highway-env extension
pip install -e .

# Install remaining dependencies
pip install gymnasium highway-env numpy scipy pandas matplotlib
pip install qpsolvers[open_source_solvers]
```

> **MATLAB figures** — `plot_results.m` reads from `data/log_data/` and writes EPS files to `mat_fig/`. No additional toolboxes are required beyond base MATLAB.

---

## Usage

### Run the three-way CBF comparison

```bash
python run_cbf_comparison.py
```

Simulates the emergency lane-change scenario under all three controllers, saves trajectory and diagnostic CSVs to `data/log_data/`, and writes comparison plots to `fig/`.

### Run the SV model-mismatch experiment

```bash
python run_sv_mismatch.py
```

Holds the CBF's internal joint model fixed at "normal" IDM while running the true SV as conservative, normal, and aggressive in separate episodes. Results are saved to `data/log_data/sv_mismatch_*.csv`.

### Generate publication figures (MATLAB)

```matlab
run('plot_results.m')
```

Reads the CSV logs and produces seven EPS figures in `mat_fig/`: velocity profiles, steering angle, acceleration, three trajectory panels with vehicle snapshots, and CBF value over time.

---

## How It Works

### Scenario

The EV starts in the upper lane at roughly 10 m/s with a static obstacle (moose) ~6 m ahead. The SV is in the lower (target) lane, slightly ahead, traveling at ~12 m/s. The EV must merge left before hitting the obstacle without colliding with the SV.

### Safety Filter (CBF-QP)

At each timestep the environment solves a small quadratic program:

$$\min_{u} \; \|u - u_{\text{nom}}\|^2_W \quad \text{s.t.} \quad \dot{H} + \kappa H \geq 0$$

where $u = (a, \delta)$ are longitudinal acceleration and steering angle, and $H$ is the safety margin evaluated at the *predicted* EV–SV geometry $T_{\text{pred}}$ seconds ahead.

### Predictive IDM Gate

The P-IDM gate $\omega \in [0,1]$ activates when the EV is predicted to be within `pidm_coop_threshold` metres of the SV's lane, `pidm_T_pred` seconds into the future. When $\omega = 1$, the SV treats the EV as its leading vehicle and decelerates via the standard IDM response. This cooperation is baked into the rollout, so the barrier captures the opening gap before it actually opens.

### Rollout and Worst-Case Evaluation

The joint state $z = [x_e, y_e, \psi, v_e, x_s, y_s, v_s]$ is integrated forward N steps (default 20 steps at 10 Hz = 2 s horizon). The barrier is then evaluated at k* = argmin_k H(z_k) — the predicted moment of closest approach — rather than always at the endpoint. For the proposed method, P-IDM braking causes H to rise over the horizon, so k* appears early and the resulting constraint is mild. For the baseline, the SV maintains speed and the gap may close, pushing k* later with a deeply negative H that makes the QP infeasible.

---

## Tech Stack

| Component | Library / Tool |
|-----------|---------------|
| Simulation environment | [highway-env](https://github.com/Farama-Foundation/HighwayEnv) + [Gymnasium](https://gymnasium.farama.org/) |
| Numerical computation | NumPy, SciPy (`scipy.optimize.minimize`) |
| QP solver | [qpsolvers](https://github.com/qpsolvers/qpsolvers) |
| Data handling | Pandas |
| Python plots | Matplotlib |
| Publication figures | MATLAB |

---

## License

This project is released for academic and research use. If you build on this work, please cite the paper below.

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{quan2026interaction,
  title={Interaction-Aware Predictive Environmental Control Barrier Function for Emergency Lane Change},
  author={Quan, Ying Shuai and Falcone, Paolo and Sj{\"o}berg, Jonas},
  journal={arXiv preprint arXiv:2603.21958},
  year={2026}
}
```
