"""Reproducible synthetic tracking demo; this is not a hardware validation.

Run: python examples/tracking_demo.py
Optional plotting dependency: python -m pip install matplotlib
"""
from pathlib import Path
import json
import numpy as np

from filterpy_rust import Q_discrete_white_noise, batch_filter, rts_smoother


def main():
    rng = np.random.default_rng(20261214)
    steps, dt = 300, 0.05
    times = np.arange(steps) * dt
    truth = np.column_stack((0.75 * times, 0.3 * times))
    observations = truth + rng.normal(0, 0.45, size=truth.shape)
    F = np.kron(np.eye(2), [[1.0, dt], [0.0, 1.0]])
    Q = Q_discrete_white_noise(2, dt=dt, var=0.05, block_size=2)
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    # Interpret sample i as the observed state after transition i.
    x = np.array([[-0.75 * dt], [0.75], [-0.3 * dt], [0.3]])
    states, covs, _, _ = batch_filter(
        observations, x=x, P=np.eye(4) * 5, F=F, Q=Q,
        H=H, R=np.eye(2) * 0.45**2,
    )
    smoothed, _, _, _ = rts_smoother(states, covs, F=F, Q=Q)
    estimates = states[:, [0, 2], 0]
    smooth_positions = smoothed[:, [0, 2], 0]
    out = Path(__file__).resolve().parent / "output"
    out.mkdir(exist_ok=True)
    np.savetxt(out / "tracking_demo.csv",
               np.column_stack((times, truth, observations, estimates, smooth_positions)),
               delimiter=",", comments="",
               header="time,true_x,true_y,observed_x,observed_y,filtered_x,filtered_y,smoothed_x,smoothed_y")
    rmse = lambda values: float(np.sqrt(np.mean((values - truth)**2)))
    metrics = {
        "data": "Synthetic constant-velocity trajectory; seeded Gaussian measurement noise",
        "seed": 20261214, "steps": steps, "dt_seconds": dt,
        "observation_rmse": rmse(observations),
        "filter_rmse": rmse(estimates),
        "smoother_rmse": rmse(smooth_positions),
        "limitation": "The linear constant-velocity model matches this synthetic system. Real sensors and nonlinear motion require separate evaluation.",
    }
    (out / "tracking_demo.json").write_text(json.dumps(metrics, indent=2) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(json.dumps(metrics, indent=2))
        print("CSV created; install matplotlib to generate the plot.")
        return
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    ax = axes[0]
    ax.scatter(observations[:, 0], observations[:, 1], s=10, alpha=.3,
               color="#94a3b8", label="Noisy measurements")
    ax.plot(truth[:, 0], truth[:, 1], color="#0f172a", linewidth=2, label="True path")
    ax.plot(estimates[:, 0], estimates[:, 1], color="#0284c7", linewidth=1.8,
            label="Rust Kalman estimate")
    ax.set(title="Tracking a moving object", xlabel="Position x", ylabel="Position y")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    ax.plot(times, observations[:, 0] - truth[:, 0], color="#94a3b8",
            linewidth=.8, alpha=.6, label="Measurement error")
    ax.plot(times, estimates[:, 0] - truth[:, 0], color="#0284c7", linewidth=1.8,
            label="Filtered error")
    ax.plot(times, smooth_positions[:, 0] - truth[:, 0], color="#0d9488",
            linewidth=1.8, label="Smoothed error (uses future data)")
    ax.axhline(0, color="#0f172a", linewidth=.7)
    ax.set(title="Position error over time", xlabel="Time (seconds)", ylabel="Error in x")
    ax.legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.12)
    fig.suptitle("FilterPy Rust: reproducible synthetic demonstration", fontsize=15, fontweight="bold")
    fig.savefig(out / "tracking_demo.png", dpi=180, facecolor="white")
    plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

