export interface HealthStatus {
  status: string;
  database: string;
  global_model_trained: boolean;
  training_in_progress: boolean;
  active_run_id: string | null;
}

export interface DatasetInfo {
  key: string;
  name: string;
  doi: string;
  url: string;
  license_name: string;
  status: string;
  available_features: string[];
  sampling_notes: string;
  limitations: string;
}

export interface HydroponicClientInfo {
  client_id: string;
  display_name: string;
  is_simulated: boolean;
  simulation_label: string;
  dataset_key: string;
  crop_type: string;
  observed_features: string[];
  total_rows: number;
  train_rows: number;
  val_rows: number;
  test_rows: number;
  status: string;
  has_local_model: boolean;
  last_mae: number | null;
  last_rmse: number | null;
  last_r2: number | null;
}

export interface SensorReading {
  timestamp: string;
  tds_ppm: number | null;
  ph: number | null;
  ec_ms_cm: number | null;
  water_temp_c: number | null;
  air_temp_c: number | null;
  humidity_pct: number | null;
  light_lux: number | null;
  co2_ppm: number | null;
}

export interface ClientReadingsResponse {
  client_id: string;
  display_name: string;
  data_source: string;
  is_live_hardware: boolean;
  simulation_notice: string;
  observed_features: string[];
  readings: SensorReading[];
}

export interface ForecastStep {
  step: number;
  horizon_minutes: number;
  timestamp: string;
  tds_ppm: number | null;
  ph: number | null;
  ec_ms_cm: number | null;
}

export interface ForecastResponse {
  client_id: string;
  model_trained: boolean;
  status: string;
  message?: string;
  model_version?: string;
  model_type?: string;
  observed_features?: string[];
  current_observation?: Record<string, number | null>;
  last_timestamp?: string;
  step_minutes?: number;
  predictions: ForecastStep[];
}

export interface EnvironmentalForecastResponse {
  stream: string;
  model_type: string;
  model_version: string;
  training_dataset: string;
  window_hours: number;
  horizon_hours: number;
  available_targets: string[];
  last_timestamp: string;
  current_observation: {
    temperature_c: number | null;
    humidity_pct: number | null;
    par_umol_m2_s: number | null;
  };
  predictions: {
    step: number;
    timestamp: string;
    temperature_c: number | null;
    humidity_pct: number | null;
    par_umol_m2_s: number | null;
  }[];
  note: string;
}

export interface RecommendationItem {
  parameter: string;
  action: string;
  trigger_mode: string;
  severity: string;
  current_value: number | null;
  predicted_value: number | null;
  target_min: number;
  target_max: number;
  explanation: string;
  safety_constraints: string[];
  dosing_note: string;
}

export interface OptimizationResponse {
  client_id: string;
  crop_type: string;
  overall_status: string;
  model_trained: boolean;
  recommendations: RecommendationItem[];
  cycle_id?: number | null;
  growth_stage?: string | null;
  target_basis?: string;
  outcome_cycles_available?: number;
  outcome_adaptation?: string;
}

export interface CropCycle {
  id: number;
  client_id: string;
  crop_type: string;
  planted_at: string;
  expected_days: number;
  target_yield_kg: number | null;
  current_stage: string;
  stage_targets: Record<string, Record<string, number>>;
  status: string;
  latest_photo: Record<string, any>;
  harvest: Record<string, any>;
}

export interface NutrientAction {
  id: number;
  client_id: string;
  cycle_id: number | null;
  action_type: string;
  amount_ml: number;
  reservoir_volume_l: number | null;
  stock_name: string;
  created_at: string | null;
}

export interface FederatedStatus {
  global_model_trained: boolean;
  latest_run: {
    run_id: string;
    status: string;
    num_rounds: number;
    current_round: number;
    local_epochs: number;
    batch_size: number;
    learning_rate: number;
    proximal_mu: number;
    error_message: string | null;
    started_at: string | null;
    completed_at: string | null;
  } | null;
}

export interface TrainingRoundInfo {
  run_id: string;
  round_number: number;
  version_tag: string;
  participating_clients: string[];
  global_test_loss: number;
  global_mae: number | null;
  global_rmse: number | null;
  global_r2: number | null;
  client_metrics: Record<string, any>;
  created_at: string | null;
}

export interface ModelVersionInfo {
  version_tag: string;
  model_type: string;
  client_id: string | null;
  round_number: number;
  metrics: Record<string, any>;
  is_active: boolean;
  created_at: string | null;
}

export interface FeedbackItem {
  id: number;
  client_id: string;
  timestamp: string;
  predicted: Record<string, number | null>;
  actual: Record<string, number | null>;
  errors: Record<string, { predicted: number | null; actual: number | null; signed_error: number | null; abs_error: number | null }>;
  intervention_taken: string;
  notes: string;
  attribution_note: string;
  created_at: string | null;
}

export interface AnalyticsResponse {
  global_metrics: {
    mae: number | null;
    rmse: number | null;
    r2: number | null;
    test_loss: number | null;
    version: string | null;
  };
  per_client_performance: {
    client_id: string;
    display_name: string;
    dataset_key: string;
    mae: number | null;
    rmse: number | null;
    r2: number | null;
  }[];
  round_progression: {
    round: number;
    version: string;
    global_test_loss: number;
    global_mae: number | null;
    global_rmse: number | null;
    global_r2: number | null;
  }[];
}

export interface SystemSettingsData {
  crop_targets: Record<string, Record<string, any>>;
  forecast_window_size: number;
  forecast_horizon: number;
  resample_freq: string;
  fl_config: Record<string, any>;
}
