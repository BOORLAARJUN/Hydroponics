# System Design: Adaptive Hydroponic Control

## Executive decision

Treat the current application as a research and recommendation prototype. It is not yet a controller that can maintain a real farm. Do not solve this by concatenating the current public datasets and training one larger GRU: the datasets do not provide synchronized water, climate, crop-stage, dosing-action, and harvest records from the same systems. Forward-filling or fabricating those missing relationships would create misleading training examples.

The production design should separate three jobs:

1. **State estimation and forecasting:** predict climate and solution conditions from timestamped sensor streams.
2. **Crop context:** estimate/confirm growth stage and select agronomist-reviewed crop targets.
3. **Safe control:** calculate a bounded intervention from reservoir state, validated stock solution, reservoir volume, and measured response. Harvest outcomes tune future policies slowly; they do not directly drive minute-to-minute dosing.

## What the repository currently does

- The nutrient federation has three dataset-level simulated clients. Each constructs the same `HydroponicGRU` architecture and trains local weights on its own partition. Flower FedProx aggregates those compatible weights into a global model. Missing values use availability masks, and the training loss is only computed for observed targets.
- The nutrient GRU input schema contains TDS, pH, EC, water temperature, air temperature, humidity, light, CO2, and availability masks. Its output targets are **only TDS, pH, and EC**. Climate variables can be input context for clients that contain them, but the nutrient model does not forecast climate.
- HydroGrowNet is the only current nutrient client with both some air telemetry and water measurements. Its water values are sampled twice a day while air values are hourly. Other nutrient clients lack most climate features. This provides limited, heterogeneous joint context, not a complete synchronized farm history.
- IoT4Lettuce is served by a separate environmental GRU for temperature, humidity, and PAR. It is not fused with the nutrient GRU or used by the nutrient optimizer.
- The photo flow currently uses a green-pixel heuristic and requires a person to confirm stage. Stage controls configured target bands; it is not an input to the federated GRU.
- Harvest feedback currently weights editable target-band profiles after three same-client/crop outcomes. It does not train the GRU, learn dose response, or prove that a target caused a yield outcome.
- The optimizer evaluates current and forecasted values against target bands. It cannot calculate a validated chemical dose because stock composition/concentration and reservoir volume are not configured. No physical sensors or actuators are connected.

## Recommended target architecture

```text
Water sensors ─┐
Climate sensors ├─> timestamped site event store ─> quality/state estimator ─┐
Crop-cycle data ┤                                                           │
Plant photos ──> vision stage service ─> human confirmation ────────────────┤
                                                                          v
                                                    task-specific forecasts
                                                    water state + climate
                                                                          |
                     crop/cultivar/stage targets ─────────────────────────┤
                     reservoir + stock metadata ─────────────────────────┤
                                                                          v
                                          constrained control / MPC planner
                                                                          |
                            operator recommendation / confirm / override
                                                                          |
                         interlocked actuator and re-measure loop (later)
                                                                          |
                     doses + sensor response + crop/harvest outcomes
                                  local learning and federated updates
```

### 1. Data contract and time alignment

Use a physical farm/system as the federated client at deployment, not a public dataset. Store observations as events with `site_id`, `reservoir_id`, `crop_cycle_id`, sensor ID, calibration version, timestamp, value, unit, quality flag, and source. Keep raw observations immutable. A derived fixed-step feature view should include a value mask **and age since last observation**; missing sensors must remain missing rather than be silently treated as current.

Keep the following distinct:

- **Water loop:** pH, EC, water temperature, reservoir level/volume, flow, and (where available) dissolved oxygen. TDS is often derived from EC using a meter-specific conversion factor, so record its source/calibration and avoid treating both as independent ground truth without a reason.
- **Climate loop:** air temperature, RH, CO2, and PPFD/PAR. Lux is not a substitute for plant-level PPFD unless the sensor and conversion are calibrated.
- **Events/actions:** nutrient stock identity and concentration, dose volume, pH up/down dose, top-up volume, pump state, mixing duration, and manual interventions.
- **Crop context:** crop/cultivar, system type, transplant date, confirmed stage, days after transplant, photo estimate/confidence, and operator correction.
- **Outcomes:** harvested mass, marketable fraction/quality, cycle duration, losses, and any confounders the grower can record.

Preserve native rates in storage. Build aligned windows for each task and include masks/time-since-observation. Never create fake EC or climate labels for clients that did not measure them.

### 2. Model structure

Do not force all tasks into one output head. Use a **multitask, masked temporal model** with:

- modality encoders for water and climate sequences, each receiving values, masks, and observation age;
- a fusion layer for synchronized water/climate context;
- crop context as categorical embeddings plus days-after-transplant and a confirmed stage/confidence representation;
- separate forecast heads for short-horizon water variables and climate variables;
- masked losses per target, so a client contributes only to heads for which it has real labels;
- local normalization/adapters where sensor scales and farm practices differ, with carefully chosen shared parameters for FedAvg/FedProx.

The plant photo should go through a separate vision classifier (or an operator-confirmed stage entry), not directly through the GRU. A photo model needs labeled images across crop, stage, camera, lighting, and growth conditions. Until then, keep the current heuristic explicitly low confidence and human-confirmed.

For a first deployment model, a simpler approach is safer: retain separate water and climate forecasters, add stage/crop context to the water forecaster when real paired training data exists, and fuse their forecasts in the control planner. A single monolithic model is not a requirement for an integrated product.

### 3. Federated learning boundaries

The federation should represent **farms**, with each farm training locally on its own synchronized climate/water/crop/action history. Start with one consistent feature and model contract. Clients with partial sensors can train only applicable task heads using masks. Climate-only farms should not be represented as if they had water labels. Use per-head aggregation or a shared trunk with task-specific aggregation so irrelevant clients do not dilute a task.

Federated learning does not fix distribution shift automatically. Track per-farm and per-crop performance, keep a local calibration layer, and allow a farm to reject a global update if its held-out local validation regresses. Add secure aggregation and a privacy threat model before making privacy claims. Maintain a rollbackable model registry.

Keep three model artifacts clearly separate:

1. **Forecast model:** predicts sensor state; current nutrient GRU belongs here.
2. **Vision stage model:** image to stage/confidence; not present as a trained model today.
3. **Control response model:** predicts the effect of an action on solution state; cannot be trained until dose and post-dose measurements are recorded.

Harvest feedback can later update a slow supervisory crop-policy layer, but not the forecast weights unless the model has a clearly defined supervised target and evaluation protocol.

### 4. Safe nutrient control

Use a two-timescale controller:

- **Fast safety loop:** sensor freshness/plausibility checks, alarm thresholds, interlocks, manual override, and deterministic operating limits. On stale/conflicting readings, inhibit dosing and request inspection.
- **Slow planning loop:** forecast conditions and propose small actions using a constrained model-predictive controller or calibrated process model. Require reservoir volume and stock concentration to translate concentration changes into dose volumes. Include maximum dose, mixing interval, pH/EC limits, pump limits, and cooldown constraints.

Initially run in **shadow mode**: display recommendations and record whether an operator accepted them. Then use supervised, staged, operator-confirmed dosing with post-mix re-measurement. Closed-loop actuation should only follow bench calibration, failure-mode review, sensor calibration, and crop-specific validation. Do not use a neural network's free-form dose prediction as the safety controller.

### 5. Evaluation required before claims

- Forecasting: chronological validation plus leave-one-farm-out and leave-one-crop-cycle-out tests; MAE/RMSE/R² by target, farm, crop, stage, and horizon; interval coverage/calibration; compare local-only, global, and personalized models.
- Vision: stage confusion matrix, per-stage precision/recall, calibration, and robustness across lighting/cameras/cultivars; report human-confirmation rate.
- Control: dose prediction error, constraint/interlock violations, overshoot, time in target band, intervention count, and recovery time. Evaluate in simulation and bench trials before any live actuation.
- Outcomes: yield and quality are farm/cycle outcomes with confounders. Use prospectively logged trials and appropriate baselines; do not report prediction accuracy as evidence of yield improvement.

## Delivery plan

1. Freeze the event schema, units, clock rules, sensor quality flags, crop-cycle IDs, and action/outcome logging. Keep hardware drivers behind adapters; a simulator can exercise the API without claiming real-farm evidence.
2. Build a data readiness report that shows, per dataset/client, which modalities overlap in time and which targets are actually observed. Use current public data for task-specific pretraining and pipeline development only.
3. Add stage and crop context to model examples only where labels and synchronized timestamps exist. Train separate/multitask heads with masked losses; do not fabricate missing modalities.
4. Add dose/action and post-dose measurements, then build and validate the process-response model. Keep recommendation mode human-approved.
5. Add operator workflow, model/version/feature provenance, alarms, audit log, rollback, and outcome review.
6. Validate on new farms and full crop cycles. Only after shadow and supervised trials pass should actuator integration be enabled.

## Current honest product statement

The repository currently demonstrates three simulated nutrient dataset clients training a federated GRU, a separate climate forecasting GRU, rule-based nutrient target recommendations, and software crop-cycle/photo-feedback workflows. It does **not** yet demonstrate one federated model learning from a complete climate + water + stage stream, validated dose-response optimization, live farm monitoring, or autonomous nutrient dosing.
