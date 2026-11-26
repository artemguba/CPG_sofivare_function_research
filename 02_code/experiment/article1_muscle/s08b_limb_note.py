"""Model-limitation check: angular velocity of the unconstrained pendulum (original vs corrected scheme)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import append_log, md_table, production_dt, write_json
from experiment.article1_muscle.metrics import static_score
from experiment.article1_muscle.model import static
from experiment.article1_muscle.s00_setup import current_run


def main() -> None:
    run = current_run()
    dt = production_dt(run)
    rows = []
    for lab, (a, b) in {"exterior": (4.0, 4.0), "onset": (6.5, 6.5), "boundary": (14.0, 15.0), "centre": (20.0, 20.0)}.items():
        for sch, d in (("legacy", 0.1), ("fixed", dt)):
            for seed in (59000, 59001, 59002):
                r = static(a, b, seed, dt_ms=d, scheme=sch)
                t, q = r["t_ms"], r["q"]
                m = t > 5000.0
                vel = (q[m][-1] - q[m][0]) / ((t[m][-1] - t[m][0]) / 1000.0)
                f = static_score(r)["freq_hz"]
                rows.append({"point": lab, "i_flex": a, "i_ext": b, "scheme": sch, "dt_ms": d, "seed": seed, "mean_angular_velocity_rad_s": vel,
                             "revolutions_per_s": abs(vel) / (2 * np.pi), "muscle_freq_hz": f, "q_range_rad": float(q.max() - q.min())})
    df = pd.DataFrame(rows)
    df.to_csv(run / "04_numerics" / "limb_rotation_check.csv", index=False)
    g = df.groupby(["point", "scheme"])[["revolutions_per_s", "muscle_freq_hz"]].median().reset_index()
    note = ("Маятник `OneDOFLimb` в SpikingNN не имеет ограничителей угла. При рабочих токах конечность непрерывно вращается "
            "(число оборотов в секунду ≈ частоте мышечного ритма) — и в исходной модели (legacy, dt = 0,1 мс), и в исправленной схеме. "
            "Афферентные сигналы (длины/скорости мышц) поэтому периодичны по углу. Мышечные результаты статьи относятся к модели в этом виде; "
            "интерпретация как физиологического сустава невозможна. Это ограничение модели, а не численной схемы.")
    write_json(run / "04_numerics" / "limb_rotation_note.json", {"note": note, "summary": g.to_dict(orient="records")})
    (run / "04_numerics" / "limb_rotation_note.md").write_text("# Ограничение модели: вращение маятника\n\n" + note + "\n\n" + md_table(g, ".3g") + "\n", encoding="utf-8")
    append_log(run, "s08b: limb rotation\n" + g.to_string())


if __name__ == "__main__":
    main()
