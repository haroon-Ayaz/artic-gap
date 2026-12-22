# Architecture

```mermaid
flowchart TD
 A[Checksummed recordings] --> B[Schema and RTS smoothing]
 B --> C[Entry events and hashed scenarios]
 B --> G[Paired footprint replay]
 C --> D[Calibration on roundabout training block]
 D --> E[One libsumo instance per worker]
 C --> F[Cloning and social histogram]
 F --> E
 E --> H[Shared actor and centralised critic]
 H --> E
 H --> I[Held-out and transfer runs]
 D --> I
 G --> J[Aggregate results]
 I --> J
 J --> K[README and credibility register]
```

The interface files are [site](Site.schema.json), [scenario](Scenario.schema.json) and [metric](Metrics.schema.json) schemas. Scenario actor tuples contain local ID, class, x and y in metres, speed in m/s and yaw in radians. Demand counts the actors initially within range. Scenario hashes cover the complete YAML text. Training uses the time-block demand stream. The hashed short windows support inspection and replay.

```mermaid
flowchart LR
 P[25 Hz frame publisher] -->|ZeroMQ XPUB / SUB| S[SUMO synchroniser]
 S --> V[Virtual articulated vehicle]
 V --> T[STRtree and polygon screen]
 T --> L[Latency and risk summaries]
 T --> V
```

Shadow traffic follows the recording independently of the virtual vehicle. Timing excludes waiting for the next frame. The controller is a route-following demonstration. Its policy timing covers steering, while risk detection and speed updates are included under geometry. The latency run uses the busiest one-minute window by summed active vehicle count. A short unpaced stress sweep duplicates actors with small offsets to measure computational load.

## Separation of evidence

Data and weights stay under the ignored data directory. Only scalar summaries, uncertainty estimates and design illustrations are published. The aggregate report is deterministic for a fixed results folder. Full training and scheduling are hardware dependent.
