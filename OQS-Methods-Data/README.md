# Final OQS simulation programs

All five methods use one parameter table and one output tree. Sample IDs are unique across methods, so their numbered outputs share `data/trajectories`, `data/reports`, and `data/logs` without collisions. Method-specific controllers, workers, configurations, and launcher scripts have distinct names.

```text
ML-Project-Final_Code/
├── oqs_parameter_dataset.csv       # all 100 rows
├── data/
│   ├── trajectories/              # completed <id>.npz
│   ├── reports/                   # <id>/<id>.json and method run state
│   ├── logs/                      # <id>.out and <id>.err
│   └── summary.txt                # completion count for each method
├── GKSL_*, HEOM_*, PT_TEMPO_*, UniTEMPO_*, HOPS_*  # programs
├── run_GKSL.sh, run_HEOM.sh, run_PT_TEMPO.sh,
│   run_UniTEMPO.sh, run_HOPS.sh
└── submit_GKSL.pbs, submit_HEOM.pbs,
    submit_UniTEMPO.pbs, submit_HOPS.pbs
```

Submit from this directory, for example `qsub submit_GKSL.pbs`. All five PBS jobs have distinct names. The two TEMPO controllers keep private intermediate work under `data/.work_PT_TEMPO` and `data/.work_UniTEMPO`. Published results and reports use the shared tree.

The Python submit scripts activate the existing `oqs` or `hops` Conda environment and verify their imports before starting work. They do not install packages, so no requirements file or Conda YAML is needed when those environments are already prepared. UniTEMPO additionally uses `Project.toml` and `Manifest.toml`; both its submit preflight and Julia workers select this project. `install_dependencies.jl` is only for initially restoring that Julia environment with `julia --project=. install_dependencies.jl` and is not run by normal submissions.

Published trajectory NPZ files contain `id`, `method`, `times`, `rho`, `physical_parameters`, `convergence_parameters`, and `runtime`. Parameter values are JSON strings readable with `np.load(..., allow_pickle=False)` and `json.loads(...)`. `physical_parameters` contains `alpha`, `d`, `omega0`, `omega_c`, `T`, `s`, and `t_max`. GKSL confidence is in its convergence parameters.

The source CSV has `analysis_end`, rather than a column named `t_end` or `t_max`. This copy adds `t_max = analysis_end` for direct lookup. The source generator describes `analysis_end` as a workload ranking horizon, so review these values before production if an equilibration horizon is required. All methods use the table value directly.

The code interprets `d` as Hilbert space dimension, with levels `0` through `d-1`. The shared model has `H_S = omega0 a†a`, coupling `a+a†`, ground-state initial condition, and spectral density `J(ω) = alpha ω^s omega_c^(1-s) exp(-ω/omega_c)`. GKSL's extra factor of two was corrected. Correlation implementations use the `⟨B(t)B(0)⟩` convention, with `-i sin(ωt)`.
