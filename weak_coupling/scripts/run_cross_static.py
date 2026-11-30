import sys, os, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from pt_cross_static import D_cross_static
res = []
t0 = time.time()
for K in [2.0, 4.0]:
    for Lam in [0.05, 0.1, 0.2]:
        a = D_cross_static(Lam, K, nv=10, nb=10)
        b = D_cross_static(Lam, K, nv=14, nb=14)
        res.append(dict(Lambda=Lam, K=K, D_cross=b, D_cross_err=2 * abs(a - b), D_cross_coarse=a))
        print(res[-1], f"{time.time()-t0:.0f}s", flush=True)
json.dump(res, open("../results/cross_static_D.json", "w"), indent=1)
