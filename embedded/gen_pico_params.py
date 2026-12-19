"""Writes the six parameter headers used by embedded/pico (seed 0):
   pendulum_4b, pendulum_5b, bicycle_4b, bicycle_5b  (integer, ctrl_params.h)
   pendulum_f32, bicycle_f32                         (float32 reference of the same trained network)
usage: python gen_pico_params.py [output_dir]   (default: pico/params next to this file)"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import bits2 as B
from verify_c import setup, train
from export_c import build, header
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "pico", "params")
for plant, make in (("pendulum", B.make_pend), ("bicycle", B.make_4d)):
    pl, d, X, calib = setup(make)
    net = train(pl, d, 0)                                   # seed 0, same network for int and float
    for b in (4, 5):
        dd = os.path.join(out, f"{plant}_{b}b"); os.makedirs(dd, exist_ok=True)
        open(os.path.join(dd, "ctrl_params.h"), "w").write(header(build(pl, net, b, calib), b, d))
    L = ["#ifndef CTRL_PARAMS_F_H", "#define CTRL_PARAMS_F_H", f"#define CTRL_NIN {d}"]
    for l, (W, bi) in enumerate(net):
        Wt = np.asarray(W, dtype=np.float32).T.flatten()    # output-major: index j*nin+i
        L.append(f"static const float L{l}_W[] = {{" + ",".join(repr(float(v)) + "f" for v in Wt) + "};")
        L.append(f"static const float L{l}_B[] = {{" + ",".join(repr(float(v)) + "f" for v in np.asarray(bi, dtype=np.float32)) + "};")
    L.append("#endif")
    dd = os.path.join(out, f"{plant}_f32"); os.makedirs(dd, exist_ok=True)
    open(os.path.join(dd, "ctrl_params_f.h"), "w").write("\n".join(L) + "\n")
    print("wrote", plant)
