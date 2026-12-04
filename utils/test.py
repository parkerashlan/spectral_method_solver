import argparse

import matplotlib.pyplot as plt
import numpy as np

from utils.lazy_fields import open_fields

parser = argparse.ArgumentParser()
parser.add_argument("--filename", type=str, default=None)
args = parser.parse_args()

with open_fields(args.filename) as fields:
    attr = fields.attrs
    dt = attr["dt"]
    t = fields.times
    t_idx = np.searchsorted(t, 1.9)
    dx = attr["dx"]
    x_idx = int(0.15 / dx)
    x, y = fields.x, fields.y
    ix0 = int(np.argmin(np.abs(x)))
    y_mask = (y >= -0.15) & (y <= 0.15)
    print(x_idx, ix0)
    print(y, y_mask)

    j = fields.get("jz", t_idx)

    y_sel = y[y_mask]
    print(y_sel)

    j_slice = j[y_mask, ix0]

    print(j_slice)
    x = np.linspace(-0.15, 0.15, len(j_slice))
    plt.plot(y_sel, j_slice)
    plt.show()
