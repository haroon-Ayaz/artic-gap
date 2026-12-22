# Driver population model card

**Purpose.** Generate test populations of entering cars and compare their decisions with observed entries. The output is a discrete longitudinal acceleration request, subject to simulator constraints.

**Inputs.** Speed, acceleration, distance to conflict, queue position, social angle and up to two nearby vehicles with distance, speed, heavy-vehicle flag and estimated sweep. A heavy flag is a length-based proxy. There are sixteen active slots and a shared actor. Cars return to SUMO control at an internal or downstream edge.

**Training.** Three random seeds per variant. Two 128-unit tanh hidden layers with a centralised value network, clipped likelihood ratios, entropy regularisation and identity-aware generalised advantage estimation. Flow increases over the curriculum. Supervised cloning uses finite differences of recorded speed and approximate neighbouring features. It does not observe trailer sweep. Training and testing share a site geometry but use separate time windows. The junction is transfer-only.

**Failure modes.** Sparse rejections, trajectory timing offsets, vehicle-mask saturation, short horizons, poor map matching and a near-zero social histogram. Cloning can stall, and a small set of successful completions can make errors look deceptively low. The credibility report uses all eligible single-car replay windows. No social preference or personality is established for an individual.

**Artifacts.** Local checkpoints contain actor weights. No private tracks or trained weights are bundled with the source. Retrain with the documented pipeline and report all seeds together.
