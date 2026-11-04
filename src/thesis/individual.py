"""Individual model: payback and replacement timing for one owner.

E_p(s) = sum_{t<s} d_t e_I,t + M_p(s) + sum_{t>=s} d_t eta_t g_TH(t), t0 = 2026, T = 2037.
Dynamic program after Kim et al. (2003): f(i) = min_x [u(i, x) + f(i + x)], f(i) = 0 for i > N.
Incumbent production emissions are sunk.
"""
