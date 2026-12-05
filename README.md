# Active Viewpoint Selection for Face Perception

Team 13 — Shih Yu Yang, Qingxiao Xu · ECEN 689 Multimodal Computer Vision

A closed-loop active-perception system. A camera orbits a 3D face rendered in NVIDIA Isaac Sim. At each viewpoint it runs face detection and identity matching (InsightFace: RetinaFace + ArcFace). It accepts the identity or moves to a new view, which recovers recognition when specular glare (skin oil, corneas, eyeglasses) hides the face.

Four viewpoint policies are compared on identical starting observations, under two controlled conditions that differ only by the presence of reflective eyeglasses.

## Team contributions (Team 13)

- **Shih-Yu Yang:** 3D head-and-eyeglass asset integration and alignment in NVIDIA Isaac Sim; asymmetric T-zone PBR skin modeling and optical lens contamination pipeline; Grace HPRC GPU cluster debugging and end-to-end execution of all controlled experiments (finalDC) and visual trajectory renders.
- **Qingxiao Xu:** Initial Isaac Sim environment prototyping and lightning talk simulation; modular evaluation pipeline scaffolding; final presentation slide deck synthesis and GitHub repository organization.

## Main results

Paired evaluation, 5 held-out test scenes × 4 start viewpoints = 20 episodes per policy and condition, budget = 5 camera moves.

**Exp. 1: T-zone + Reflective Glasses + Camera Contamination**

| Policy | Success Rate | Budget Exhausted | Mean Steps | Path Length (m) | Mean Previews |
|---|---:|---:|---:|---:|---:|
| random | 85% | 15% | 1.00 | 0.468 | 0 |
| greedy_heuristic | 100% | 0% | 0.85 | 0.283 | 0 |
| greedy_preview | 100% | 0% | 0.80 | 0.259 | 7.65 |
| learned | 100% | 0% | 0.95 | 0.270 | 0 |

**Exp. 2: T-zone Only (no glasses) + Camera Contamination**

| Policy | Success Rate | Budget Exhausted | Mean Steps | Path Length (m) | Mean Previews |
|---|---:|---:|---:|---:|---:|
| random | 45% | 55% | 1.44 | 0.969 | 0 |
| greedy_heuristic | 45% | 55% | 2.22 | 1.226 | 0 |
| greedy_preview | 60% | 40% | 1.33 | 0.731 | 32.60 |
| learned | 55% | 45% | 2.09 | 0.624 | 0 |

Column definitions (from `avs/evaluate.py`, `summarize()`):

- **Success Rate**: fraction of episodes accepted with the correct identity.
- **Budget Exhausted**: fraction of episodes that used all 5 moves without an accepted view.
- **Mean Steps**: mean step index at acceptance over successful episodes (0 = Step-0 view).
- **Path Length**: mean total camera travel (m) over valid episodes.
- **Mean Previews**: mean candidate renders per episode. Only `greedy_preview` renders candidates before moving; `learned` uses zero previews.

Correct-acceptance vs. action budget (`results/success_vs_budget.csv`; approximate, budget-5 values match the table):

| Budget | Exp. 1 random | Exp. 1 heuristic | Exp. 1 preview | Exp. 1 learned | Exp. 2 random | Exp. 2 heuristic | Exp. 2 preview | Exp. 2 learned |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.55 | 0.55 | 0.55 | 0.55 | 0.15 | 0.15 | 0.15 | 0.15 |
| 1 | 0.60 | 0.65 | 0.75 | 0.65 | 0.25 | 0.15 | 0.40 | 0.30 |
| 2 | 0.70 | 0.95 | 0.95 | 0.85 | 0.30 | 0.25 | 0.50 | 0.30 |
| 3 | 0.70 | 1.00 | 0.95 | 1.00 | 0.45 | 0.35 | 0.55 | 0.35 |
| 4 | 0.85 | 1.00 | 1.00 | 1.00 | 0.45 | 0.35 | 0.60 | 0.50 |
| 5 | 0.85 | 1.00 | 1.00 | 1.00 | 0.45 | 0.45 | 0.60 | 0.55 |

**Reading the result.** With reflective glasses, the heuristic and learned policies reach 100% correct acceptance within 3 moves, and greedy preview reaches it at 4; random plateaus at 85%. Without glasses, success drops to 45–60% for all policies. The learned policy reaches 100% with glasses and 55% without, using zero preview renders. Greedy preview renders about 8 (glasses) to 33 (no glasses) candidate views per episode for a similar result.

**Caveat.** 20 paired episodes per condition on one enrolled identity. A difference of one or two episodes is not statistically strong. `incorrect_accept` is not reported because only one identity was enrolled.

### Reproducing the table

`results/main_results.csv` holds the values above. To rebuild the table from a fresh evaluation run on the cluster, run the two `eval_*_finalDC.sbatch` jobs (see *Full run*), then:

```bash
python scripts/make_results_table.py --root .
```

This reads `results/exp1_glasses_contam_finalDC/summary.csv` and `results/exp2_noglasses_contam_finalDC/summary.csv`. Those raw outputs are generated on the cluster and are not checked in.

## Method

1. **Render.** A head asset (`Head_Lee_Perry_Smith.usdz`) with an asymmetric T-zone roughness/specular/bump map. Optional reflective eyeglasses (`Glasses.usdz`). Camera contamination: veiling glare plus dust-like scattering. The key light is randomized per scene: azimuth ∈ [−80°, 80°], elevation ∈ [−10°, 50°], intensity ∈ [0.5, 1.8]. Lighting is paired across conditions and policies.
2. **Observe.** At each view, `avs/perception.py` computes:
   - D_t: RetinaFace detection confidence
   - C_t: ArcFace cosine similarity to the enrolled `subject_01` template
   - G_t: glare fraction, the share of face-box pixels with V ≥ 0.90 and S ≤ 0.28
3. **Stop rule** (`runs/accept_formal_DC.json`): accept when **D_t ≥ 0.70 and C_t ≥ 0.27**. G_t is a feature and degradation signal, not a stopping threshold.
4. **Move.** 14 discrete spherical-orbit moves: Δaz ∈ {−30°, −15°, 0°, +15°, +30°} × Δel ∈ {−15°, 0°, +15°}, excluding (0°, 0°). Radius r = 0.7 m. Out-of-bounds moves are masked. Budget: 5 moves.
5. **Learned policy.** Offline, `avs/collect.py` renders every neighbour view and labels each move by ΔQ(s_t, a) = Q_{t+1} − Q_t. `avs/train.py` fits a 2-layer MLP `[128, 128]` on scene-grouped splits (70 / 15 / 15 %: 21 / 4 / 5 scenes). At test time the MLP scores moves from the current observation with no previews.

| Policy | Decision mechanism |
|---|---|
| `random` | uniform random legal move |
| `greedy_heuristic` | move away from the glare centroid, prefer frontal views |
| `greedy_preview` | renders every candidate before moving (preview baseline) |
| `learned` | MLP predicts action value from observable features, zero previews |

All four policies share the same scene, lighting, start viewpoint, Step-0 observation and stop rule (`avs/evaluate.py`).

## Repository layout

```
avs/                         core package (only envs/isaac_env.py imports Isaac Sim, lazily)
  collect.py                 offline data collection: next-view labels (Isaac or mock backend)
  train.py                   MLP training, scene-grouped splits, validation-based checkpointing
  evaluate.py                paired evaluation of the four policies → summary.csv, episodes.jsonl, plots
  policies.py                random, greedy_heuristic, greedy_preview, learned
  perception.py              InsightFace wrapper, glare metric G_t, lens contamination
  features.py, model.py      observation/action features and the Q-model
  actions.py                 14-move spherical orbit, movement cost, masking
  scenes.py, enroll.py       scene sampling, gallery enrollment
  dataset.py, types.py, config.py, plots.py
  envs/                      base interface, Isaac Sim environment, mock environment
configs/isaac_example.yaml   full experiment configuration
runs/accept_formal_DC.json   formal stopping rule
scripts/
  _isaac_exec.sh             runs a script inside the Isaac Sim 5.1 container
  run_exp1_contam_fast.sbatch  exp. 1 collect → train → evaluate (glasses)
  run_exp2_contam_fast.sbatch  exp. 2 collect → train → evaluate (no glasses)
  eval_exp1_finalDC.sbatch     final paired evaluation, glasses, formal rule
  eval_exp2_finalDC.sbatch     final paired evaluation, no glasses, formal rule
  render_slide8_one.py, render_slide8_warm.sbatch, stitch_slide8_grid.py   slide 8 trajectory figure
  make_results_table.py      rebuilds the results table from summary.csv
results/
  main_results.csv           slide 7 table (both conditions, all policies)
  success_vs_budget.csv      correct acceptance vs budget (approximate)
docs/
  Team13_Final_Presentation.pptx
requirements.txt
```

## Setup

Python 3.10+.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Quick check without a GPU or simulator

The mock backend runs the full collect → train → evaluate chain on CPU. It validates the software only, not face-perception performance.

```bash
.venv/bin/python -m avs.collect  --config configs/isaac_example.yaml env.backend=mock collect.n_scenes=8 collect.starts_per_scene=2
.venv/bin/python -m avs.train    --config configs/isaac_example.yaml env.backend=mock train.datasets=[data/isaac_v1] train.epochs=3
.venv/bin/python -m avs.evaluate --config configs/isaac_example.yaml env.backend=mock eval.accept_file=runs/accept_formal_DC.json
```

Outputs go to `data/isaac_v1/`, `runs/isaac_v1/` and `results/isaac_v1/`.

## Full run (Isaac Sim, GPU)

Requirements:

- NVIDIA GPU node and an Isaac Sim 5.1.0 Singularity/Apptainer image. Set `ISAAC_SANDBOX=/path/to/isaacsim.sif`.
- The assets referenced in `configs/isaac_example.yaml` under `assets/`: `Head_Lee_Perry_Smith.usdz`, `Glasses.usdz`, `roughness_tzone_asym.png`, `specular_asym.png`, `bump_grain_asym.png`. They are not included here.
- InsightFace `buffalo_l` weights (downloaded on first use, or pre-placed).

From the repository root:

```bash
mkdir -p logs
export ISAAC_SANDBOX=/path/to/isaacsim.sif
sbatch scripts/run_exp1_contam_fast.sbatch    # collect + train, glasses
sbatch scripts/run_exp2_contam_fast.sbatch    # collect + train, no glasses
sbatch scripts/eval_exp1_finalDC.sbatch       # final evaluation, glasses      (needs run_exp1)
sbatch scripts/eval_exp2_finalDC.sbatch       # final evaluation, no glasses   (needs run_exp2)
python scripts/make_results_table.py --root .
```

Run the `run_*` jobs before the `eval_*` jobs, because the evaluations need the checkpoints and gallery those jobs produce. The scripts use `PROJ_DIR`, falling back to the Slurm submit directory or the current directory. The GPU request lines (`--gres`, `--mem`, `--time`) are set for our cluster and may need editing.

## Limitations

- **One enrolled identity**, so `incorrect_accept_rate` is not a meaningful security metric yet.
- ArcFace ran on CPU fallback in our cluster environment.
- The learned MLP is trained mainly on identity quality (Q_t ≈ q_id), with no explicit glare penalty. Planned next step: Q_t = C_t − λG_t, with recollected data and retraining.
- Only 5 test scenes and 20 paired episodes per condition.
