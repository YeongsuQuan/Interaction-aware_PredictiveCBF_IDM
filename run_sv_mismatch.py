"""
run_sv_mismatch.py

Test the proposed CBF with a FIXED joint model (normal IDM) while the ACTUAL
SV behaviour varies across three IDM styles: conservative, normal, aggressive.

This isolates the model-mismatch effect: the CBF always assumes a "normal" SV,
but the true SV is slower (conservative) or faster/more-eager (aggressive).

Usage:
    python run_sv_mismatch.py
"""

import os
import time

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import highway_env_LC  # registers custom env


# ─────────────────────────────────────────────────────────────────────────────
# Episode runner (minimal — only collects what we need to plot)
# ─────────────────────────────────────────────────────────────────────────────

def run_episode(sv_style: str,
                joint_style: str = "normal",
                max_steps: int = 200,
                seed: int | None = 123,
                verbose: bool = True) -> dict:
    """
    Run one proposed-CBF episode.

    Parameters
    ----------
    sv_style    : actual SV IDM style  ("conservative" | "normal" | "aggressive")
    joint_style : CBF internal model   (fixed to "normal" in this experiment)
    """
    config = {
        "cbf_type": "proposed",
        "proposed_cbf_mode": "nominal",
        "joint_model_idm_style": joint_style,
        "sv_idm_style":          sv_style,
    }
    env = gym.make("highway-env-lc-test-v0", render_mode=None, config=config)
    sim_freq = env.unwrapped.config.get("simulation_frequency", 10)
    dt = 1.0 / sim_freq

    if verbose:
        print(f"  joint={joint_style}  sv_true={sv_style}  seed={seed}")

    obs, _ = env.reset(seed=seed)
    env_u  = env.unwrapped
    road   = env_u.road

    t_list, ev_speed, sv_speed, delta_list, h_curr_list = [], [], [], [], []

    for step in range(max_steps):
        obs, _, terminated, truncated, info = env.step(env.action_space.sample())

        t_sim    = step * dt
        ego      = env_u.vehicle
        speed_e  = float(getattr(ego, "speed", 0.0))
        delta_e  = float(getattr(ego, "delta_cmd", np.nan))
        h_curr   = float(getattr(env_u,  "last_h_curr", np.nan))

        # Find SV
        speed_s = np.nan
        if road is not None:
            for veh in road.vehicles:
                if veh is not ego:
                    speed_s = float(getattr(veh, "speed", np.nan))
                    break

        t_list.append(t_sim)
        ev_speed.append(speed_e)
        sv_speed.append(speed_s)
        delta_list.append(delta_e)
        h_curr_list.append(h_curr)

        if verbose and (step % 20 == 0 or terminated or truncated):
            print(f"    step={step:3d}  t={t_sim:.2f}s  "
                  f"v_e={speed_e:.2f}  v_s={speed_s:.2f}  delta={delta_e}")

        if terminated or truncated:
            if verbose:
                print(f"    Episode ended at step {step}")
            break

    env.close()

    return {
        "t":          np.array(t_list),
        "ev_speed":   np.array(ev_speed,   dtype=float),
        "sv_speed":   np.array(sv_speed,   dtype=float),
        "delta":      np.array(delta_list, dtype=float),
        "h_curr":     np.array(h_curr_list, dtype=float),
        "sv_style":   sv_style,
        "joint_style": joint_style,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

STYLE_COLORS = {
    "conservative": "#2196F3",   # blue
    "normal":       "#4CAF50",   # green
    "aggressive":   "#F44336",   # red
}
STYLE_LABELS = {
    "conservative": "SV conservative",
    "normal":       "SV normal",
    "aggressive":   "SV aggressive",
}
LINE_STYLES = {
    "conservative": "-",
    "normal":       "--",
    "aggressive":   ":",
}


def plot_sv_mismatch(results: dict[str, dict]) -> None:
    """
    results : {"conservative": series_dict, "normal": ..., "aggressive": ...}
    Produces a 3-panel figure: EV speed | SV speed | EV steering angle.
    """
    plt.rcParams.update({
        "font.size": 14, "axes.labelsize": 16, "axes.titlesize": 15,
        "legend.fontsize": 13, "xtick.labelsize": 13, "ytick.labelsize": 13,
        "axes.linewidth": 1.8,
    })

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    fig.suptitle(
        "Proposed CBF (joint model = normal IDM)\n"
        "Effect of true SV behaviour on EV response",
        fontsize=15, fontweight="bold"
    )

    panel_specs = [
        ("ev_speed",  r"$v_e$ [m/s]",    "EV speed"),
        ("sv_speed",  r"$v_s$ [m/s]",    "SV speed"),
        ("delta",     r"$\delta_e$ [rad]", "EV steering angle"),
    ]

    for ax, (key, ylabel, title) in zip(axes, panel_specs):
        for style in ["conservative", "normal", "aggressive"]:
            if style not in results:
                continue
            ser = results[style]
            ax.plot(
                ser["t"], ser[key],
                color=STYLE_COLORS[style],
                ls=LINE_STYLES[style],
                lw=2.5,
                label=STYLE_LABELS[style],
            )
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.tick_params(direction="in", length=5, width=1.5)
        for sp in ax.spines.values():
            sp.set_linewidth(1.8)

    # h_curr as a 4th reference panel (optional, useful for safety check)
    # Uncomment if desired:
    # ax_h = axes[2].twinx()
    # for style, ser in results.items():
    #     ax_h.plot(ser["t"], ser["h_curr"], alpha=0.3, lw=1,
    #               color=STYLE_COLORS[style], ls=LINE_STYLES[style])
    # ax_h.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    # ax_h.set_ylabel("h_curr", fontsize=10)

    axes[-1].set_xlabel(r"$t$ [s]")
    axes[0].legend(loc="best", frameon=True)

    plt.tight_layout()
    os.makedirs("fig", exist_ok=True)
    out = "fig/sv_mismatch_comparison.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Saved {out}")
    plt.show()


def save_results_csv(results: dict[str, dict]) -> None:
    os.makedirs("data/log_data", exist_ok=True)
    for style, ser in results.items():
        path = f"data/log_data/sv_mismatch_{style}.csv"
        pd.DataFrame({k: ser[k] for k in ["t", "ev_speed", "sv_speed", "delta", "h_curr"]}
                     ).to_csv(path, index=False)
        print(f"Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    max_steps    = 200
    seed         = 123
    joint_style  = "normal"    # fixed CBF internal model for all 3 runs
    sv_styles    = ["conservative", "normal", "aggressive"]

    print("=" * 65)
    print("SV MISMATCH EXPERIMENT")
    print(f"  CBF joint model : {joint_style}")
    print(f"  SV true styles  : {sv_styles}")
    print(f"  seed={seed}  max_steps={max_steps}")
    print("=" * 65)

    results = {}
    for sv_style in sv_styles:
        print(f"\n--- SV style: {sv_style.upper()} ---")
        results[sv_style] = run_episode(
            sv_style=sv_style,
            joint_style=joint_style,
            max_steps=max_steps,
            seed=seed,
            verbose=True,
        )

    print("\n--- Saving CSVs ---")
    save_results_csv(results)

    print("\n--- Plotting ---")
    plot_sv_mismatch(results)

    # Summary table
    print("\n" + "=" * 65)
    print(f"{'Style':<15}  {'Steps':>6}  {'min v_e':>8}  {'min v_s':>8}  "
          f"{'min h':>8}  {'|delta| mean':>13}")
    print("-" * 65)
    for style in sv_styles:
        s = results[style]
        n = len(s["t"])
        print(f"{style:<15}  {n:>6}  "
              f"{np.nanmin(s['ev_speed']):>8.3f}  "
              f"{np.nanmin(s['sv_speed']):>8.3f}  "
              f"{np.nanmin(s['h_curr']):>8.3f}  "
              f"{np.nanmean(np.abs(s['delta'])):>13.4f}")
    print("=" * 65)


if __name__ == "__main__":
    main()
