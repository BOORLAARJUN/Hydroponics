# Federated Multi-Output GRU for Hydroponic Nutrient Forecasting Across Three Dataset Clients

> **Manuscript scope and evidence.** This manuscript reports only the nutrient forecasting experiment. It describes the implementation in this repository and results from three simulated dataset clients trained with FedProx. It does not report a physical farm deployment. Metrics come from the saved three-seed experiment in `data/reports/three_dataset_federated_results.json`; no results are invented or inferred from training loss.

## Abstract

Hydroponic sensor datasets are often collected under different systems and may contain different subsets of water-quality variables. This work implements a federated multi-output gated recurrent unit (GRU) forecaster across three dataset-level clients: an aquaponic lettuce water-quality dataset, a hydroponic lettuce TDS time series, and the HydroGrowNet Batavia dataset. Each client retains a chronological training, validation, and test partition. The model uses a shared 20-channel input schema consisting of ten normalized sensor or image-derived variables and ten availability masks; it predicts four future 15-minute steps for TDS, pH, and electrical conductivity (EC). Local training uses masked mean-squared error with a FedProx proximal penalty, followed by sample-count-weighted global parameter aggregation. Five communication rounds were run with three local epochs per round and three random seeds. Final-round test metrics are reported separately for each client and observed target. Across seeds, the TDS-only client achieved MAE 37.94 plus/minus 1.56 ppm and R-squared 0.857 plus/minus 0.024, while HydroGrowNet achieved TDS MAE 345.35 plus/minus 20.23 ppm and R-squared -1.502 plus/minus 0.258. The aquaponic client achieved pH MAE 0.232 plus/minus 0.009 and R-squared 0.579 plus/minus 0.026. Performance therefore varies substantially across datasets and targets; the results demonstrate an executable three-client federated prototype, not reliable universal nutrient forecasting or improved crop yield. The clients are dataset simulations in one process, not independent deployed farms.

**Keywords:** hydroponics; federated learning; FedProx; GRU; nutrient forecasting; time-series prediction

## 1. Introduction

Maintaining suitable hydroponic nutrient-solution conditions requires monitoring variables such as TDS, pH, and EC. Models trained on one growing system may not transfer directly to another because sensor availability, measurement cadence, concentration ranges, and cultivation methods differ. Federated learning offers a way to train a shared model from local client updates while retaining each client's raw training partition in its local directory.

This project investigates a federated GRU forecasting design using three public lettuce datasets with heterogeneous sensor coverage. The research question is: **How does the implemented global GRU perform on chronological held-out observations from each of three dataset-level clients after FedProx aggregation?** This study evaluates forecast error only. It does not estimate nutrient mixing ratios, dosing quantities, crop yield, or post-harvest outcomes.

The contribution is an implemented end-to-end research prototype that (1) harmonizes observed sensor variables and explicit availability masks, (2) performs local GRU updates with FedProx regularization, (3) aggregates updates into a global model, and (4) reports test metrics separately by client and target. Reporting is separated by target because ppm, pH units, and mS/cm cannot be combined into a physically meaningful single MAE or RMSE.

## 2. System Architecture

The application uses three dataset-level local clients for the nutrient experiment. Each client reads only its own train, validation, and test CSV files. HydroGrowNet contributes timestamp-matched sensor observations and sampled image-derived plant growth proxies. The global model distributes the same GRU parameters to the clients, receives their locally updated parameters, and aggregates them using sample-count-weighted FedProx strategy aggregation. The aggregated model is saved as the global checkpoint and can be used by the forecasting API.

```text
Aquaponic dataset ──> Local GRU client A ──┐
Hydroponic TDS ─────> Local GRU client B ──┼─> FedProx weighted aggregation
HydroGrowNet ───────> Local GRU client C ──┘             │
                    <── shared global GRU parameters ─────┘
                                  │
                       versioned global checkpoint
                                  │
                   multi-horizon TDS / pH / EC forecast
```

The current orchestrator simulates clients inside the backend process using Flower's `FedProx` strategy and `NumPyClient` interface. It is not a networked federation deployment. The local client directories are separate, but this architecture does not by itself provide secure aggregation, differential privacy, or a production privacy guarantee.

## 3. Methodology

### 3.1 Datasets and client definition

One client is assigned to each source dataset. The aquaponic dataset is no longer split into two temporal clients.

| Client | Dataset | DOI | Native observations used | Resampled rows: train / validation / test |
|---|---|---|---|---:|
| `client_aquaponic` | Water Quality Parameters for Lettuce Aquaponic System using IoT Sensors | `10.17632/447dppnf9h.1` | TDS, pH, water temperature | 1,306 / 279 / 281 |
| `client_hydroponic_tds` | Hydroponic Lettuce TDS Time-Series Dataset | `10.17632/kjkpy2zv7m.1` | TDS only | 985 / 211 / 212 |
| `client_hydrogrownet` | HydroGrowNet of Batavia Dataset | `10.17632/g6cm3v3wdp.5` | TDS, pH, EC, water and air temperature, humidity, light, CO₂, sampled image proxies | 5,915 / 1,267 / 1,268 |

The three datasets differ in operating system and measurement coverage. The aquaponic dataset is not a pure hydroponic system. The TDS-only client has no pH or EC labels. HydroGrowNet water chemistry is measured sparsely relative to its hourly environmental data. These differences are treated as client heterogeneity, not as evidence that the clients are independent farms.

### 3.2 Preprocessing and temporal partitions

Dataset-specific parsers map observed columns into a canonical schema: TDS (ppm), pH, EC (mS/cm), water temperature, air temperature, humidity, light, CO2, plant green-pixel fraction, and plant foreground fraction. HydroGrowNet image archives were sampled at up to 50 image segments per date and camera (5,012 segments aggregated into 598 timestamp buckets); image features were joined to the nearest sensor row within 30 minutes. These pixel fractions are relative growth proxies, not calibrated leaf-area measurements or verified stage labels. Every value has an explicit binary availability mask. Missing variables are not fabricated; they are masked from model input and target loss. Sensor values outside configured bounds are treated as invalid. Records are resampled to 15-minute intervals using dataset-specific bounded forward filling. Each client is split chronologically into training, validation, and test periods with a 16-step gap between partitions. Preprocessing means and standard deviations are computed using training partitions only.

### 3.3 GRU model

The multi-output forecaster is a two-layer GRU with hidden size 64 and dropout 0.15. It receives 12 historical steps, with 20 input channels per step: eight normalized sensor fields, two image-derived growth proxies, and ten availability masks. Other clients have unavailable masks for the visual inputs. Crop stage is not a GRU input in this experiment; the application uses operator-confirmed stage to select optimizer target bands. A layer-normalized hidden state and fully connected head produce four future steps for each of three targets: TDS, pH, and EC. At the 15-minute resampling cadence, the forecast covers 15, 30, 45, and 60 minutes ahead.

The training objective is masked mean-squared error, computed only where a target was observed. A client without a target variable still contributes gradients for its observed targets and does not contribute fabricated target labels for unavailable variables.

### 3.4 Federated optimization

At the start of each round, each client receives the current global parameters and trains locally for three epochs. The local objective adds a FedProx proximal penalty with μ = 0.01 to the masked forecasting loss. The Flower FedProx strategy aggregates client parameters weighted by the number of local training sequences. All three clients participate in every round (`fraction_fit = 1.0`). The global GRU is updated for five rounds.

Three independent initializations were run with seeds 17, 29, and 41. The reported global model for each seed is the model after the fifth communication round; test results were not used to select a round. The latest application checkpoint is the seed-41 fifth-round global model. Client-local checkpoints are saved under the three corresponding `models/clients/` directories.

### 3.5 Evaluation protocol and metrics

Each final-round global model is evaluated against every client's held-out test partition. MAE and RMSE are reported in the target's physical units, and R² is computed per client and target. The table reports the mean and standard deviation across the three random seeds. The count is the number of observed target-horizon values included per seed; overlapping sequence windows mean these values are not independent samples.

No single global MAE or RMSE is reported because averaging TDS ppm, pH, and EC mS/cm creates a unit-incoherent score. The saved training metadata contains legacy aggregate fields for dashboard compatibility, but the manuscript uses only the per-client, per-target metrics from the raw evaluation records. No persistence, local-only, centralized pooled, or FedAvg baseline was run in this experiment, so the results do not establish a performance gain attributable to federated learning.

## 4. Results

The three-client FedProx runs completed five rounds for all three seeds. Per-target test metrics for the final global checkpoint of each seed are summarized below.

| Dataset client | Target | Values per seed | MAE (mean ± SD) | RMSE (mean ± SD) | R² (mean ± SD) |
|---|---|---:|---:|---:|---:|
| Aquaponic | TDS (ppm) | 1,064 | 26.822 plus/minus 5.497 | 33.754 plus/minus 4.994 | 0.478 plus/minus 0.156 |
| Aquaponic | pH | 1,064 | 0.232 plus/minus 0.009 | 0.333 plus/minus 0.010 | 0.579 plus/minus 0.026 |
| Hydroponic TDS | TDS (ppm) | 788 | 37.938 plus/minus 1.557 | 47.227 plus/minus 3.890 | 0.857 plus/minus 0.024 |
| HydroGrowNet | TDS (ppm) | 678 | 345.352 plus/minus 20.234 | 418.627 plus/minus 21.581 | -1.502 plus/minus 0.258 |
| HydroGrowNet | pH | 678 | 0.622 plus/minus 0.042 | 0.985 plus/minus 0.032 | -0.184 plus/minus 0.077 |
| HydroGrowNet | EC (mS/cm) | 678 | 0.643 plus/minus 0.006 | 0.975 plus/minus 0.006 | -0.554 plus/minus 0.018 |

No test score is reported for targets absent from a client's source dataset. The negative R² values on HydroGrowNet indicate that the predictions are worse than the test-set mean predictor for those targets under the R² definition. The strong TDS-only client result does not transfer to the HydroGrowNet TDS series, which has a much larger MAE and negative R². The test therefore shows substantial dataset dependence.

## 5. Discussion

The experiment confirms that the repository can train a shared GRU from three local dataset clients with different observation masks and produce a global checkpoint. The per-target metrics also show that the current global model is not uniformly accurate across domains. A strong result on the TDS-only client coexists with weak transfer to the HydroGrowNet chemistry measurements. pH is more stable on the aquaponic client than on HydroGrowNet. These differences are consistent with substantial variation in data ranges, sampling procedures, and cultivation context, but the current experiment does not isolate the cause.

The results establish a baseline for the three-client simulated architecture, not evidence that federated learning is better than local training or centralized training. Such a conclusion requires matched baselines using identical splits, preprocessing, model capacity, and random seeds. More independent datasets and client-level holdouts are required before claiming generalization to unseen farms or crop cycles.

## 6. Limitations and Threats to Validity

1. **Simulated clients:** the three clients are public dataset partitions executed in one backend process, not independent operating farms.
2. **Domain heterogeneity:** the aquaponic client is not identical to a hydroponic farm; sensor coverage and sampling methods differ across sources.
3. **Sparse and missing targets:** the TDS-only client cannot supervise pH or EC; HydroGrowNet water measurements are sparse compared with the resampled timeline.
4. **No comparison baselines:** there are no matched local-only, centralized, FedAvg, or persistence runs, so the effect of FedProx is not quantified.
5. **No field evidence:** there are no physical sensors, dosing actions, reservoir-volume records, crop-yield outcomes, or post-harvest feedback in this experiment.
6. **Limited external validity:** no unseen farm, crop, or future year was held out. Three dataset clients do not establish generalization to future deployed systems.
7. **Privacy scope:** local CSV partitions and parameter aggregation in one process do not provide a formal privacy guarantee.
8. **Visual feature scope:** only 5,012 sampled image segments were reduced to relative pixel fractions; camera identity and plant identity were not tracked longitudinally, and no growth-stage labels were available.
9. **Metric scope:** reported standard deviations are across three seeds on the same fixed test partitions, not confidence intervals over independent farms.

## 7. Future Work

Future evaluation should compare FedProx with local-only, FedAvg, and centralized baselines on identical chronological partitions and multiple seeds. A leave-one-dataset-out experiment would measure transfer to an unseen source, while additional independent farms and repeated growing cycles would be needed to assess real client generalization. Better harmonization of target units, cadence, calibration, and sensor-quality metadata is also needed. Any nutrient dosing optimizer should be evaluated separately with measured dosing actions, reservoir volume, and outcome data rather than inferred from forecast metrics alone.

## 8. Conclusion

This paper reports a three-client federated nutrient GRU built from three different public lettuce datasets. Each dataset is represented by one local training client, and local updates are aggregated using FedProx. Held-out performance is uneven: TDS R-squared is 0.857 on the TDS-only client and -1.502 on HydroGrowNet. The HydroGrowNet client includes sampled image-derived inputs, but these proxies do not resolve its poor chemistry forecast scores. The results support an implemented multimodal-input federated forecasting prototype and show substantial domain dependence. They do not establish universal nutrient accuracy, improvement over non-federated methods, yield benefits, or real-farm deployment.

## Data and Code Availability

The three dataset-level partitions are under `data/clients/client_aquaponic/`, `data/clients/client_hydroponic_tds/`, and `data/clients/client_hydrogrownet/`. The global GRU bundle is under `models/global/latest/`; the three local client bundles are under matching paths in `models/clients/`. The image-feature preparation command is `python -m scripts.extract_hydrogrownet_vision_features`; derived features and sampling metadata are under `data/derived/`. The reproducible experiment runner is `scripts/run_three_dataset_federated_experiment.py`; saved per-seed and per-client results are in `data/reports/three_dataset_federated_results.json`. Dataset reuse must follow the licenses and terms of the cited sources.

## References

1. Water Quality Parameters for Lettuce Aquaponic System using IoT Sensors. Mendeley Data, version 1. DOI: [10.17632/447dppnf9h.1](https://doi.org/10.17632/447dppnf9h.1).
2. Hydroponic Lettuce TDS Time-Series Dataset. Mendeley Data, version 1. DOI: [10.17632/kjkpy2zv7m.1](https://doi.org/10.17632/kjkpy2zv7m.1).
3. HydroGrowNet of Batavia Dataset. Mendeley Data, version 5. DOI: [10.17632/g6cm3v3wdp.5](https://doi.org/10.17632/g6cm3v3wdp.5).
4. Li, T. et al. “Federated Optimization in Heterogeneous Networks.” *Proceedings of Machine Learning and Systems*, 2020. (FedProx.)
