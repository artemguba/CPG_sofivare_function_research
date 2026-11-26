# Article 1 muscle revision

New versioned pipeline. Original archives and `experiment/article1_final/` are not modified.

```powershell
cd C:\Users\User\Desktop\CPG\Rybak_CPG\Дифференциальные_методы_изучения_CPG
.\SpikingNN\.venv\Scripts\python.exe -m experiment.article1_muscle.run_all --n-jobs 18
```

Resume from a step:

```powershell
.\SpikingNN\.venv\Scripts\python.exe -m experiment.article1_muscle.run_all --n-jobs 18 --from-step 3 --run-dir article1_muscle_revision\<run_id>
```

Integrator-only (required first):

```powershell
.\SpikingNN\.venv\Scripts\python.exe -m experiment.article1_muscle.run_all --n-jobs 18 --stop-after 2
```

Output: `article1_muscle_revision\<timestamp>_<git>/`
