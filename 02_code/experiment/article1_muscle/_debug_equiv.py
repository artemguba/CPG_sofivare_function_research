import numpy as np

from experiment.article1_final.sim import _iapp
from experiment.article1_muscle.model import extract, static
from experiment.fullsys import build_fullsys

dt, seed = 0.1, 50000
np.random.seed(seed)
sysm = build_fullsys(seed=seed, disabled=None, ic_noise_std=0.5)
ex = extract(sysm)
p, s = ex["params"], ex["state"]
net = sysm.net
iapp = _iapp(14.0, 14.0, 0.0)
I_in = net.Q_app.dot(iapp) + net.Q_aff.dot(sysm.Limb.output)
print("I_in", I_in[1], "types", type(net.Q_app), np.asarray(net.Q_app).dtype, np.asarray(iapp).dtype)
Vp, Up = net.V_prev.copy(), net.U_prev.copy()
dV = 0.04 * np.power(Vp, 2) + 5 * Vp + 140 - Up + I_in + np.sum(net.I_syn, axis=1)
Vn = Vp + dt * dV
sysm.step(dt, Iapp=iapp)
print("numpy replica V1", repr(Vn[1]), "spikingnn", repr(sysm.net.V[1]))
new = static(14.0, 14.0, seed, duration_ms=1.0, dt_ms=dt, scheme="legacy", noise_percent=0.0, rec_dt_ms=dt)
print("kernel", repr(new["V"][0][1]))
x = Vp[1]
print("terms", repr(0.04 * x * x), repr(0.04 * np.power(x, 2)), repr(5 * x), repr(Up[1]), repr(net.a[1]), repr(net.c[1]), repr(net.b[1]))
print("Vp dtype", Vp.dtype, "c", p["c"][1], "U", s["U"][1], Up[1])
