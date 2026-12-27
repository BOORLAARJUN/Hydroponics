# Federated learning methodology and current limits

## Existing implementation audit

The nutrient workflow implements a PyTorch GRU and uses Flower's `FedProx` strategy and `NumPyClient` interface. It instantiates client objects inside the API/backend process, so it is an in-process simulation rather than a networked deployment. A separate IoT4Lettuce environmental runner uses a masked GRU, client-local FedProx objectives, and sample-count-weighted aggregation in one training process. Neither workflow launches independent farm services or provides a formal privacy guarantee.

The current nutrient-model roster has exactly three active Mendeley dataset clients: aquaponic lettuce, hydroponic TDS, and HydroGrowNet. The prior aquaponic A/B time-split partitions are marked inactive and excluded from future aggregation. The environmental experiment separately has four IoT4Lettuce stream clients; those are outside the nutrient model and all come from one greenhouse experiment.

## IoT4Lettuce suitability

OpenSILEX describes one greenhouse facility and one experiment during one lettuce growth season. Irrigation (50% or 75% ETc) and fertilizer (100/200/300 ppm N) form treatment factors with plant-level replication. This supports a possible simulation organized by treatment groups, with chronological plant-level holdouts and explicit shared greenhouse context. Such groups would be experimental clients, **not real farms**. Before training, the client construction must show that each client has sufficient target observations, that treatment membership is linked without ambiguity, and that global preprocessing uses only training data.

The dataset's documented environmental time series contains greenhouse/outdoor temperature and relative humidity plus PAR. It does not establish measured pH, EC or TDS series. The repository now trains and evaluates a separate environmental GRU on the climate tables; this model is not a nutrient forecaster and is not connected to nutrient dosing advice. Plant growth measurements are sparse and still need a separate target/time alignment design.

## Required changes before claiming production Flower FL

1. Keep each simulated client's partition and local feedback buffer in its own mounted directory.
2. Run Flower server and client processes as distinct services or use a clearly named simulation runner, rather than describing direct in-process calls as a deployed server/client topology.
3. Use one shared model configuration and feature mapping; fit scaler statistics from training data only, with the privacy implications of any aggregated statistics stated.
4. Keep chronological holdouts local. Evaluate per client and report the chosen global aggregation rule and weighting.
5. Record round duration, serialized model-update bytes and client participation from actual runs.
6. Store personalized checkpoints on each client. Do not upload raw observations, validation/test rows, or feedback rows.
7. Do not claim nutrient training from IoT4Lettuce: its verified nutrient targets are unavailable. The current IoT4Lettuce experiment is explicitly environmental forecasting.

The latest three-client nutrient run, its global checkpoint, per-client local checkpoints, and per-seed/per-target metrics are recorded in `data/reports/three_dataset_federated_results.json`. Earlier nutrient run artifacts remain versioned for traceability. Neither dataset simulation demonstrates cross-farm generalization or production privacy. The separate environmental metrics are not included in the nutrient research paper.
