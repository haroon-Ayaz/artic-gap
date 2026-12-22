# artic-gap

A SUMO roundabout simulator with an articulated tractor–semitrailer model, calibrated traffic and learned drivers. It compares rigid and articulated footprints on the same paths, then tests driver behaviour against drone recordings at a roundabout and a second junction.

## Results at a glance

1. **Calibration reduced held-out roundabout loss by 20.9%.** Across three seeds the mean fell from 8.13 to 6.43 after 208 calibration trials.
2. **Learned drivers matched entry speeds more closely than default SUMO.** On the held-out roundabout, the distance between recorded and simulated speed distributions was 0.36 m/s for MAPPO with SVO, 0.36 m/s for selfish MAPPO and 1.35 m/s for default SUMO.
3. **Vehicle geometry changed the conflict count.** Across 24 simulated stress runs the rigid footprint flagged 189 vehicle pairs under the time-to-collision threshold and the articulated footprint flagged 168. Only the rigid footprint flagged the 21 differing pairs.
4. **Shadow replay sustained 25 Hz.** Across 1,500 frames the 95th percentile compute time was 5.46 ms, with 0 steps over the 40 ms budget.

My reading is that a single rigid pose can obscure where a trailer actually travels. The direction of the resulting error depends on the manoeuvre. These two synthetic placements test the detector independently of how often the situation occurs.

![Two constructed trailer contact tests](docs/geometry.svg)

Start with the [operations guide](docs/operations.md), [architecture](docs/architecture.md), [kinematics](docs/kinematics.md), [model card](docs/model-card.md), [validity limits](docs/odd.md) or [credibility register](docs/credibility.md).

## Data and geometry

| Recording | Tracks | Vehicle classes | Long candidates | Map RMS (m) | Envelope IoU [95% CI] | Max offset (m) [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| rounD 00 | 348 | car 287, van 14, truck 13, bus 9 | 3 | 3.60 | 0.78 [0.74, 0.81] | 1.58 [0.78, 2.60] |
| inD 00 | 384 | car 296, truck_bus 28 | 12 | 5.92 | 0.78 [0.75, 0.81] | 1.16 [0.77, 1.48] |


Long candidates are at least 14 m. Known buses are excluded. The junction combines buses and trucks, so vehicle type is uncertain. IoU compares a model sweep to the observed single-box sweep. There are no observed articulation angles. Map RMS measures distance to approximate route centrelines sampled every fifth frame. Both networks remain coarse.

| Site | Nearby pairs | Rigid TTC | Articulated TTC | Rigid only | Trailer only | Rigid PET | Articulated PET |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rounD | 34 | 1 | 1 | 0 | 0 | 7 | 7 |
| inD | 94 | 0 | 0 | 0 | 0 | 8 | 8 |


The paired screen uses one count per candidate and neighbour. TTC assumes constant velocities and headings. PET uses occupancy of a small patch inside the shared sweep. The two screens are separate. [Replay intervals and sample sizes](results/replay.json) use resampling by long vehicle.

In the recorded sample, neither geometry flagged a pair missed by the other. The difference appeared in simulated stress tests. It does not establish a real-world reduction in risk.

## Gap acceptance

| Split | Bounding class | Entries | With rejection | MLE (s) | Raff (s) | Follow-up (s) | Short clearance fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | all | 142 | 2 | 1.07 | 1.64 | — | 0.00 [0.00, 0.00] |
| train | car | 125 | 2 | 1.06 | 1.64 | — | 0.00 [0.00, 0.00] |
| train | van | 10 | 0 | — | — | — | 0.00 [0.00, 0.00] |
| train | HGV | 7 | 0 | — | — | — | 0.00 [0.00, 0.00] |
| test | all | 52 | 0 | — | — | — | 0.00 [0.00, 0.00] |
| test | car | 45 | 0 | — | — | — | 0.00 [0.00, 0.00] |
| test | van | 1 | 0 | — | — | — | 0.00 [0.00, 0.00] |
| test | HGV | 6 | 0 | — | — | — | 0.00 [0.00, 0.00] |
| transfer | all | 41 | 6 | 1.71 | 5.07 | — | 0.12 [0.02, 0.22] |
| transfer | car | 37 | 6 | 1.72 | 5.07 | — | 0.14 [0.03, 0.24] |
| transfer | van | 0 | 0 | — | — | — | — |
| transfer | HGV | 4 | 0 | — | — | — | 0.00 [0.00, 0.00] |


The first 70% of the roundabout recording supplies training data with a ten-second exclusion band around the boundary. The remaining block is the test set. The junction is transfer-only. Entries require an observed bounding vehicle within the analysis window. HGV denotes a pooled heavy-vehicle proxy here. A dash indicates missing evidence. The train-only car versus heavy comparison gave KS 0.206 and p=0.889, so one driver parameter set was retained. Sparse rejections make the fitted gap thresholds unstable. [Per-arm estimates and conditional bootstrap intervals](results/gaps.json) exclude unidentified resamples.

## Calibration

| Split | Default loss | Calibrated loss |
| --- | --- | --- |
| train | 7.23 ± 0.12 | 5.52 ± 0.09 |
| test | 8.13 ± 0.23 | 6.43 ± 0.18 |
| transfer | 14.72 ± 0.13 | 15.99 ± 0.10 |


Optuna evaluated 208 Krauss configurations with three demand-matched seeds. Lower loss is better. Calibration improved the roundabout score and worsened transfer. Loss sums Wasserstein distances for accepted gaps, entry speed, conflicting speed and the binary short-clearance indicator (weight five), plus absolute critical-gap error and headway distance. Each unavailable term contributes a fixed penalty of two. Training uses edge transitions as a fast proxy for geometric gates. Compare within each split. [Seed-level losses](results/calibration.json).

| Parameter | Selected value |
| --- | --- |
| jmTimegapMinor | 1.94031 |
| impatience | 0.00678 |
| jmIgnoreFoeProb | 0.11561 |
| jmIgnoreFoeSpeed | 3.14911 |
| tau | 0.71443 |
| speedFactor | 0.81944 |


## Human-likeness ladder

**Social Value Orientation (SVO) is poorly identified in this sample.** Across 142 entries, drivers rejected only 2 gaps. Most entries therefore show what a driver accepted without revealing what they would refuse. The model placed 140 estimates at its zero-degree boundary. That concentration reflects limited evidence and cannot establish that those drivers were selfish.

The shared actors trained on 2,441,700 decisions. The two MAPPO variants produced similar entry-speed errors. Neither consistently outperformed SUMO across measures and sites.

| Split | Driver | Gap s | Entry m/s | Conflicting m/s | TTC s | Short fraction | ADE m | FDE m | Collision IDs | Off-network IDs | Stalls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | default | 1.86 ± 0.13 | 1.35 ± 0.24 | 1.10 ± 0.08 | 0.81 ± 0.03 | 0.00 ± 0.00 | 6.17 ± 0.02 | 9.57 ± 0.04 | 0 | 0 | 0 |
| test | calibrated | 2.08 ± 0.09 | 0.38 ± 0.06 | 0.53 ± 0.08 | 0.99 ± 0.16 | 0.00 ± 0.00 | 6.18 ± 0.01 | 9.69 ± 0.06 | 0 | 0 | 0 |
| test | clone | 9.04 ± 0.56 | 1.19 ± 0.10 | 1.20 ± 0.08 | 4.22 ± 0.05 | 0.00 ± 0.00 | 9.19 ± 0.00 | 16.81 ± 0.01 | 0 | 0 | 39 |
| test | self | 1.82 ± 0.16 | 0.36 ± 0.07 | 0.52 ± 0.09 | 1.17 ± 0.22 | 0.00 ± 0.00 | 7.85 ± 0.41 | 13.46 ± 1.00 | 0 | 0 | 0 |
| test | svo | 1.93 ± 0.07 | 0.36 ± 0.05 | 0.51 ± 0.09 | 1.10 ± 0.12 | 0.00 ± 0.00 | 7.26 ± 0.01 | 12.04 ± 0.01 | 0 | 0 | 0 |
| transfer | default | 4.69 ± 0.04 | 4.07 ± 0.04 | 3.61 ± 0.09 | 1.43 ± 0.07 | 0.10 ± 0.02 | 4.90 ± 0.02 | 6.62 ± 0.05 | 0 | 0 | 0 |
| transfer | calibrated | 4.52 ± 0.10 | 3.28 ± 0.08 | 5.29 ± 0.06 | 1.42 ± 0.05 | 0.18 ± 0.02 | 4.89 ± 0.02 | 6.62 ± 0.05 | 0 | 0 | 0 |
| transfer | clone | 6.01 ± 0.32 | 5.46 ± 1.24 | 5.59 ± 0.51 | 1.66 ± 0.90 | 0.19 ± 0.13 | 6.13 ± 0.02 | 9.63 ± 0.04 | 0 | 0 | 32 |
| transfer | self | 4.42 ± 0.07 | 3.08 ± 0.08 | 5.06 ± 0.11 | 1.27 ± 0.11 | 0.17 ± 0.02 | 5.53 ± 0.17 | 8.10 ± 0.41 | 0 | 0 | 0 |
| transfer | svo | 4.53 ± 0.14 | 3.14 ± 0.04 | 5.17 ± 0.03 | 1.36 ± 0.04 | 0.17 ± 0.00 | 5.30 ± 0.01 | 7.55 ± 0.03 | 0 | 0 | 0 |


First five scores are distribution distances. ADE and FDE compare a single controlled car with its recorded position over three seconds, with neighbours replayed on mapped routes. Values show means ± population SD across seeds. Failure counts sum unique vehicle IDs within each run across the three seeds. Limited completions can distort apparent accuracy. See [distribution tests, KS statistics and intervals](results/evaluation.json) and [controlled replay](results/log_replay.json).

## Mixed traffic

| Demand | Lorries | Control | Rigid TTC | Artic TTC | PET | veh/h | Trip s | Offset m | SRT ratio | Collision IDs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.8× | 1 | Human | 2.00 ± 0.00 | 1.67 ± 0.47 | 0.00 ± 0.00 | 648.00 ± 135.76 | 7.00 ± 0.43 | 2.76 ± 0.06 | 1.09 ± 0.13 | 2.33 ± 0.47 |
| 0.8× | 1 | Rule | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 648.00 ± 135.76 | 11.60 ± 0.00 | 2.58 ± 0.00 | 0.63 ± 0.00 | 2.33 ± 0.47 |
| 0.8× | 3 | Human | 5.00 ± 0.82 | 4.67 ± 1.25 | 2.67 ± 0.47 | 800.00 ± 11.31 | 6.91 ± 0.23 | 2.81 ± 0.02 | 1.21 ± 0.05 | 2.67 ± 0.47 |
| 0.8× | 3 | Rule | 2.00 ± 0.00 | 2.00 ± 0.00 | 3.00 ± 0.00 | 800.00 ± 11.31 | 12.13 ± 0.00 | 2.73 ± 0.00 | 0.63 ± 0.00 | 0.00 ± 0.00 |
| 2.0× | 1 | Human | 6.67 ± 0.94 | 5.67 ± 1.25 | 1.00 ± 0.00 | 1144.00 ± 378.12 | 6.73 ± 0.19 | 2.71 ± 0.02 | 1.21 ± 0.07 | 5.00 ± 3.56 |
| 2.0× | 1 | Rule | 8.00 ± 0.00 | 6.67 ± 0.47 | 1.00 ± 0.00 | 1360.00 ± 209.53 | 15.67 ± 0.34 | 2.67 ± 0.08 | 0.63 ± 0.00 | 8.00 ± 1.63 |
| 2.0× | 3 | Human | 19.33 ± 0.94 | 18.00 ± 2.16 | 4.33 ± 0.47 | 1136.00 ± 520.06 | 10.47 ± 0.20 | 2.84 ± 0.05 | 1.25 ± 0.04 | 10.67 ± 3.30 |
| 2.0× | 3 | Rule | 19.00 ± 1.63 | 16.33 ± 0.94 | 3.00 ± 0.82 | 1264.00 ± 589.62 | 23.93 ± 8.45 | 2.78 ± 0.01 | 0.64 ± 0.00 | 8.67 ± 1.70 |


Demand multipliers compress or expand observed start times. The mixed experiment applies external steering to heavy vehicles. SUMO handles longitudinal following for the human baseline. The rule controller also checks nearby body conflicts and caps speed. The roll column is a steering-based proxy. SUMO collision notifications include snap and rigid-body effects. Treat these runs as stress tests. The controller has unresolved conflicts and is unsuitable for deployment.

## Shadow replay

The 25 Hz replay processed 1500 frames in 59.96 seconds with 0 compute steps above 40 ms. A separate load test duplicates scene participants. Its first observed slowdown below real time was at 480 peak actors. This is a compute test, not a traffic-capacity estimate.

| Stage | Median ms | p95 ms |
| --- | --- | --- |
| sync_physics | 0.91 | 1.14 |
| policy | 0.05 | 0.06 |
| geometry | 3.33 | 4.28 |
| total | 4.30 | 5.46 |


Peak sampled CPU use was 15.1 core equivalents. The GPU peaked at 16% compute and 509 MiB resident memory. Small neural updates shared the workload with CPU simulation. [Resource summary](results/resources.json).

## Credibility

Each count represents a row in the [credibility register](docs/credibility.md). Recorded-data rows compare models with observations or mark missing labels. Stress tests and the UK site have no matched observations, so red in those sections means unvalidated. A stress-test row represents one measure in one run.

### Recorded data

| Metric family | Green | Amber | Red |
| --- | --- | --- | --- |
| Gap acceptance | 0 | 5 | 27 |
| Speed | 0 | 10 | 10 |
| Trajectory | 0 | 0 | 20 |
| Conflict measures | 0 | 0 | 10 |
| Failure modes | 0 | 0 | 6 |

### Simulated stress tests

| Metric family | Green | Amber | Red |
| --- | --- | --- | --- |
| Conflict measures | 0 | 0 | 96 |
| Failure modes | 0 | 0 | 72 |
| Efficiency | 0 | 0 | 96 |
| Lorry motion | 0 | 0 | 120 |

### UK site

| Metric family | Green | Amber | Red |
| --- | --- | --- | --- |
| Gap acceptance | 0 | 0 | 4 |
| Speed | 0 | 0 | 2 |
| Trajectory | 0 | 0 | 2 |
| Conflict measures | 0 | 0 | 6 |
| Failure modes | 0 | 0 | 3 |
| Efficiency | 0 | 0 | 5 |
| Lorry motion | 0 | 0 | 5 |


## Metric dictionary

| Key | Definition | Unit | Threshold | Basis | Articulated geometry |
| --- | --- | --- | --- | --- | --- |
| gap | seconds between rear clearance or first observation and next front arrival | s | — | entry gate | no |
| critical_gap | exp fitted lognormal location using interval-censored entry choices | s | — | Troutbeck | no |
| headway | successive same-arm entry times when following driver queued | s | — | queue rule | no |
| forced | fraction of accepted entries with projected residual gap below 1 s | fraction | 1 | exploratory PET proxy | no |
| entry | speed at entry gate | m/s | — | observed | no |
| circ | speed of bounding conflicting vehicle | m/s | — | observed | no |
| ttc | first overlap under fixed headings and velocity using separating axes | s | 1.50 | FHWA SSAM | yes |
| pet | time between clearance and occupation of the same patch | s | 5 | FHWA SSAM | yes |
| min_sep | minimum polygon distance | m | 0 | contact | yes |
| max_drac | positive closing speed squared over twice clearance above 0.1 m | m/s² | — | kinematics proxy | yes |
| ttc_conflicts | unordered pairs reaching TTC threshold including overlaps | pairs | 1.50 | adapted SSAM | yes |
| pet_conflicts | pair and zone visits within PET threshold | visits | 5 | adapted SSAM | yes |
| delay | elapsed approach time less 3 s floor at zero per arm | s | — | experiment reference | no |
| queue | mean vehicles below 0.5 m/s on incoming edges | vehicles | 0.50 | operational proxy | no |
| queue95 | 95th percentile of queue across steps | vehicles | — | operational proxy | no |
| throughput | unique vehicles reaching an outbound edge per simulation hour | veh/h | — | observed | no |
| journey | spawn to first outbound edge for completed designated lorries | s | — | observed | no |
| offtracking | maximum nearest front axle path distance from trailer axle | m | — | model | yes |
| apron_s | trailer vertex inside assumed 7.9 m radius accumulated by vehicle | s | 7.90 | design assumption | yes |
| apron_events | rising edges of the sampled encroachment flag | events | — | design assumption | yes |
| roll | speed squared times steering curvature divided by 0.35g | ratio | 0.70 | NZTA reference and exploratory cap | no |
| angle | absolute wrapped articulation at first outbound edge | degrees | — | model | yes |
| ade | mean centre displacement over 15 steps | m | 2 | preregistered | no |
| fde | centre displacement at three seconds | m | 4 | preregistered | no |
| collisions | unique ids in SUMO collision notifications | vehicles | 0 | SUMO | no |
| offroad | ids observed with empty road id | vehicles | 0 | network diagnostic only | no |
| stalls | ids stationary on approach for over 30 s | vehicles | 30 | experiment | no |


The ladder uses a rigid TTC proxy for comparability with the recorded boxes. Trailer polygons apply in the paired and mixed screens. See the [method notes and sources](docs/methods.md) for thresholds, limitations and references.

## Sources and reproduction

The [rounD](https://levelxdata.com/round-dataset/) and [inD](https://levelxdata.com/ind-dataset/) samples come from the [trajectory support repository](https://github.com/ZhuoCaooo/trajectory_dataset_support). [Checksums](SHA256SUMS) fix the inputs. The UK abstraction uses © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under ODbL. Publications, individual tracks and raw files are excluded from Git.

Run `make verify` for synthetic tests and report consistency. Follow the [reproduction instructions](docs/operations.md) for the full pipeline.
