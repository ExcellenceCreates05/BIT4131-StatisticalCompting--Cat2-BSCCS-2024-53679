"""Topic 12: Random numbers and Monte Carlo estimation of pi."""

import matplotlib.pyplot as plt
import numpy as np

from project_utils import save_figure


rng = np.random.default_rng(2024)
sizes = [1_000, 5_000, 20_000, 50_000]

for size in sizes:
    x = rng.uniform(-1, 1, size)
    y = rng.uniform(-1, 1, size)
    estimate = 4 * ((x**2 + y**2) <= 1).mean()
    print(
        f"N={size:>6}: estimate={estimate:.5f}, "
        f"error={abs(estimate-np.pi):.5f}"
    )

N = sizes[-1]
x = rng.uniform(-1, 1, N)
y = rng.uniform(-1, 1, N)
inside = x**2 + y**2 <= 1
running = 4 * np.cumsum(inside) / np.arange(1, N + 1)

figure, ax = plt.subplots(figsize=(9, 5))
ax.plot(running, color="steelblue")
ax.axhline(np.pi, color="red", linestyle="--", label=f"True pi={np.pi:.5f}")
ax.set(title="Monte Carlo Convergence for pi",
       xlabel="Number of random points", ylabel="Estimated pi")
ax.legend()
print("Saved:", save_figure("12_monte_carlo_pi.png", figure))
print("\nInterpretation:")
print("The estimate uses the fraction of uniform points falling inside the unit "
      "circle; as sample size grows, random noise generally decreases.")
