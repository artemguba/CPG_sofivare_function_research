# Frozen plan — uniform G5 map (TZ 20.10.2026 19:44)

Object: muscle forces \(F_F(t)\), \(F_E(t)\) only. No CPG spikes, limb, synapse weights, hysteresis, or new current switches.

Protocol (16.10.2026 release): duration 10 s, score last 5 s, dt = 0.0125 ms, scheme=fixed, relative noise \(\sigma_k=0.05\max(|J_k|,1)\), frozen classifier `atlas_type` of 13.10.2026 18:24. Thresholds are not retuned.

G5 = {0,5,…,200}², 1681 nodes, n=20 predeclared survey realizations each. L = {34,…,42}², 81 nodes, n=100. (20,20) to n=100.

Extra n=100 (frozen before the new map): G5 nodes outside L whose Wilson 95% CI *upper* bound for `antiphase_peaks` on the n=20 survey sample is ≥ 0.8, plus 4-adjacent G5 neighbors.

Working-point tag (does not change atlas labels): Wilson *lower* bound of `antiphase_peaks` share ≥ 0.8 and `dt_pass` at 0.0125 vs 0.00625 ms with frozen TOL. dt failures are `dt_unresolved`.

Seeds reused across cells are allowed; within a cell realizations are distinct seeds. Old runs are credited only if protocol matches and the NPZ exists.
