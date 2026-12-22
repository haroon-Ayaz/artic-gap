# Adding a roundabout

The third configuration represents a UK freight-route roundabout for software testing. Only the topology and approximate geometry are derived from the map. Freight demand is a scenario assumption. The two circulating lanes and four entry directions are represented by the ring generator. Approach lengths, speeds and arrival rate are design values.

Source © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL. The reference arc is [way 4239528](https://www.openstreetmap.org/way/4239528). Connected arcs with the same roundabout name were grouped. A local tangent-plane approximation gives mean radius from the node centroid. Angles use incoming way endpoints, rounded to degrees anticlockwise from east. The source map is excluded.

1. Copy the UK configuration to a new folder under `sites/`. Enter arm bearings in increasing angular order, centreline radius, number of lanes, driving side, approach length, speeds and synthetic hourly demand.
2. Run `python -m artic_gap.sim.network`. The generator passes `--lefthand` for left-hand sites and orders circulating edges clockwise.
3. Use `python -m pytest tests/test_sim.py::test_uk -q` to verify the reference network runs for a minute. Inspect junction priorities and reachability before using a new configuration.
4. Leave every unobserved condition red. A new real recording requires a separate coordinate transform, event gates and split declaration.

No new network code is required for the reference site. Its first configuration and successful network build occurred during implementation. No independent onboarding stopwatch was recorded.
