"""Topic 11: Numerical optimization."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from project_utils import save_figure


def rosenbrock(point):
    x, y = point
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2


initial = np.array([-1.0, 1.0])
result = minimize(rosenbrock, x0=initial, method="BFGS")

print("Objective: f(x,y) = (1-x)^2 + 100(y-x^2)^2")
print("Initial value:", initial)
print("Algorithm: BFGS")
print("Converged:", result.success)
print("Optimum x:", np.round(result.x, 5))
print("Function value:", f"{result.fun:.8f}")
print("Iterations:", result.nit)
print("Function evaluations:", result.nfev)
print("Status:", result.message)

x = np.linspace(-2, 2, 300)
y = np.linspace(-1, 3, 300)
X, Y = np.meshgrid(x, y)
Z = rosenbrock([X, Y])

figure, ax = plt.subplots(figsize=(8, 5))
ax.contour(X, Y, Z, levels=np.logspace(-1, 3, 20), cmap="viridis")
ax.plot(initial[0], initial[1], "ko", label="Initial value")
ax.plot(result.x[0], result.x[1], "r*", markersize=15, label="Estimated optimum")
ax.set(title="Rosenbrock Function Contour", xlabel="x", ylabel="y")
ax.legend()
print("Saved:", save_figure("11_numerical_optimization.png", figure))
print("\nInterpretation:")
print("The algorithm converged near the known optimum (1, 1), where the "
      "Rosenbrock function equals 0.")
