# Main-sequence fit. The saccadic main sequence: peak velocity rises with amplitude and
# saturates. Standard saturating-exponential model (Bahill et al. 1975):
#
#     Vpeak(A) = Vmax * (1 - exp(-A / C))
#
# Vmax is the asymptotic peak velocity, C sets how fast it saturates.

import numpy as np
from scipy.optimize import curve_fit


def model(a, vmax, c):
    return vmax * (1.0 - np.exp(-a / c))


def fit(amps, vpeaks):
    amps = np.asarray(amps, dtype=float)
    vpeaks = np.asarray(vpeaks, dtype=float)
    if len(amps) < 4:
        return None
    p0 = [max(vpeaks.max(), 1.0), max(np.median(amps), 1.0)]
    try:
        params, _ = curve_fit(
            model, amps, vpeaks, p0=p0,
            bounds=([1.0, 0.1], [5000.0, 200.0]), maxfev=5000,
        )
    except (RuntimeError, ValueError):
        return None
    xs = np.linspace(0.0, max(amps.max(), 1.0), 100)
    ys = model(xs, *params)
    return {"vmax": float(params[0]), "c": float(params[1]), "xs": xs, "ys": ys}
