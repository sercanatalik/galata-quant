"""The VaR oracle: galata-desk's test book, computed independently with numpy.

    uv run --with numpy python3 crates/galata-quant/tests/var_oracle.py

Prints the figures `var.rs`'s tests hold the crate to.
"""
import numpy as np

v = np.array([0.02, 0.03, 0.01])
rho = np.array([[1, 0.8, 0.2], [0.8, 1, 0.1], [0.2, 0.1, 1]])
S = rho * np.outer(v, v)
w = np.array([10000.0, 5000.0, -3000.0])
z = 2.326347874040841
sp = np.sqrt(w @ S @ w)
print("var", repr(z * sp))
print("components", [repr(x) for x in w * z * (S @ w) / sp])
