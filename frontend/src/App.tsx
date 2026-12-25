import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Cpu,
  Database,
  Droplets,
  FlaskConical,
  GitBranch,
  Info,
  LayoutDashboard,
  LogOut,
  MessageSquarePlus,
  Play,
  RefreshCw,
  Settings as SettingsIcon,
  Sprout,
  TrendingUp,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, clearStoredAuth, getStoredToken, getStoredUser } from './api/client';
import { LoginModal } from './components/LoginModal';
import type {
  AnalyticsResponse,
  ClientReadingsResponse,
  DatasetInfo,
  FederatedStatus,
  FeedbackItem,
  ForecastResponse,
  HealthStatus,
  HydroponicClientInfo,
  ModelVersionInfo,
  OptimizationResponse,
  SystemSettingsData,
  TrainingRoundInfo,
} from './types';

type TabKey =
  | 'overview'
  | 'systems'
  | 'monitoring'
  | 'forecasting'
  | 'optimization'
  | 'federated'
  | 'feedback'
  | 'analytics'
  | 'settings';

const NAV_ITEMS: { key: TabKey; label: string; icon: React.ReactNode }[] = [
  { key: 'overview', label: 'Overview', icon: <LayoutDashboard className="w-4 h-4" /> },
  { key: 'systems', label: 'Hydroponic Systems', icon: <Cpu className="w-4 h-4" /> },
  { key: 'monitoring', label: 'Live Monitoring', icon: <Activity className="w-4 h-4" /> },
  { key: 'forecasting', label: 'AI Forecasting', icon: <TrendingUp className="w-4 h-4" /> },
  { key: 'optimization', label: 'Nutrient Optimization', icon: <FlaskConical className="w-4 h-4" /> },
  { key: 'federated', label: 'Federated Learning', icon: <GitBranch className="w-4 h-4" /> },
  { key: 'feedback', label: 'Feedback', icon: <MessageSquarePlus className="w-4 h-4" /> },
  { key: 'analytics', label: 'Analytics', icon: <BarChart3 className="w-4 h-4" /> },
  { key: 'settings', label: 'Settings', icon: <SettingsIcon className="w-4 h-4" /> },
];

export default function App() {
  const [user, setUser] = useState<{ username: string; role: string } | null>(
    getStoredToken() ? getStoredUser() : null
  );
  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [selectedClient, setSelectedClient] = useState<string>('client_aquaponic_a');

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [clients, setClients] = useState<HydroponicClientInfo[]>([]);
  const [readings, setReadings] = useState<ClientReadingsResponse | null>(null);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [optimization, setOptimization] = useState<OptimizationResponse | null>(null);
  const [flStatus, setFlStatus] = useState<FederatedStatus | null>(null);
  const [flRounds, setFlRounds] = useState<TrainingRoundInfo[]>([]);
  const [modelVersions, setModelVersions] = useState<ModelVersionInfo[]>([]);
  const [feedbackList, setFeedbackList] = useState<FeedbackItem[]>([]);
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [settingsData, setSettingsData] = useState<SystemSettingsData | null>(null);

  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [actionMsg, setActionMsg] = useState<string | null>(null);

  // FL form state
  const [flForm, setFlForm] = useState({
    num_rounds: 3,
    local_epochs: 2,
    batch_size: 32,
    learning_rate: 0.001,
    proximal_mu: 0.01,
    fraction_fit: 1.0,
  });

  // Feedback form state
  const [fbForm, setFbForm] = useState({
    actual_tds: '',
    actual_ph: '',
    actual_ec: '',
    intervention_taken: 'NONE',
    notes: '',
  });

  const loadCoreData = useCallback(async () => {
    if (!user) return;
    setLoading(true);
    setErrorMsg(null);
    try {
      const [h, ds, cl, flS, flR, mv, an, st] = await Promise.all([
        api.health(),
        api.getDatasets(),
        api.getClients(),
        api.getFederatedStatus(),
        api.getFederatedRounds(),
        api.getModelVersions(),
        api.getAnalytics(),
        api.getSettings(),
      ]);
      setHealth(h);
      setDatasets(ds);
      setClients(cl);
      setFlStatus(flS);
      setFlRounds(flR);
      setModelVersions(mv);
      setAnalytics(an);
      setSettingsData(st);

      if (cl.length > 0 && !cl.some((c) => c.client_id === selectedClient)) {
        setSelectedClient(cl[0].client_id);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load dashboard data');
    } finally {
      setLoading(false);
    }
  }, [user, selectedClient]);

  const loadClientSpecific = useCallback(async () => {
    if (!user || !selectedClient || clients.length === 0) return;
    try {
      const [rd, fc, opt, fb] = await Promise.all([
        api.getClientReadings(selectedClient, 60),
        api.getForecast(selectedClient),
        api.getOptimization(selectedClient),
        api.getFeedback(selectedClient),
      ]);
      setReadings(rd);
      setForecast(fc);
      setOptimization(opt);
      setFeedbackList(fb);
    } catch {
      // Handled gracefully per-section if client partitions aren't prepared yet
    }
  }, [user, selectedClient, clients.length]);

  useEffect(() => {
    loadCoreData();
  }, [loadCoreData]);

  useEffect(() => {
    loadClientSpecific();
  }, [loadClientSpecific]);

  // Poll when FL training is in progress
  useEffect(() => {
    if (!flStatus?.latest_run || flStatus.latest_run.status !== 'running') return;
    const timer = setInterval(() => {
      loadCoreData();
    }, 4000);
    return () => clearInterval(timer);
  }, [flStatus, loadCoreData]);

  if (!user) {
    return <LoginModal onSuccess={(username, role) => setUser({ username, role })} />;
  }

  const handleLogout = () => {
    clearStoredAuth();
    setUser(null);
  };

  const handleStartTraining = async () => {
    setActionMsg(null);
    setErrorMsg(null);
    try {
      const res: any = await api.startFederatedTraining(flForm);
      setActionMsg(`Started Federated Learning run ${res.run_id} (${res.num_rounds} rounds).`);
      loadCoreData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to start training');
    }
  };

  const handlePersonalize = async (cid: string) => {
    setActionMsg(null);
    setErrorMsg(null);
    try {
      await api.personalizeClient(cid, 3);
      setActionMsg(`Personalized local GRU model for ${cid}.`);
      await loadCoreData();
      await loadClientSpecific();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Personalization failed');
    }
  };

  const handleRecordFeedback = async (e: React.FormEvent) => {
    e.preventDefault();
    setActionMsg(null);
    setErrorMsg(null);
    const predStep = forecast?.predictions?.[0];
    try {
      await api.recordFeedback({
        client_id: selectedClient,
        timestamp: new Date().toISOString(),
        predicted: {
          tds_ppm: predStep?.tds_ppm ?? null,
          ph: predStep?.ph ?? null,
          ec_ms_cm: predStep?.ec_ms_cm ?? null,
        },
        actual: {
          tds_ppm: fbForm.actual_tds ? Number(fbForm.actual_tds) : null,
          ph: fbForm.actual_ph ? Number(fbForm.actual_ph) : null,
          ec_ms_cm: fbForm.actual_ec ? Number(fbForm.actual_ec) : null,
        },
        intervention_taken: fbForm.intervention_taken,
        notes: fbForm.notes,
      });
      setActionMsg('Feedback recorded and appended to local client training buffer.');
      setFbForm({ actual_tds: '', actual_ph: '', actual_ec: '', intervention_taken: 'NONE', notes: '' });
      loadClientSpecific();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to record feedback');
    }
  };

  const handleSaveSettings = async () => {
    if (!settingsData) return;
    setActionMsg(null);
    setErrorMsg(null);
    try {
      await api.updateSettings({
        crop_targets: settingsData.crop_targets,
        forecast_window_size: settingsData.forecast_window_size,
        forecast_horizon: settingsData.forecast_horizon,
        fl_config: settingsData.fl_config,
      });
      setActionMsg('System settings saved to PostgreSQL.');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to save settings');
    }
  };

  const activeClientObj = clients.find((c) => c.client_id === selectedClient);

  return (
    <div className="min-h-screen flex bg-slate-950 text-slate-100">
      {/* Sidebar */}
      <aside className="w-64 shrink-0 bg-slate-900 border-r border-slate-800 flex flex-col">
        <div className="p-5 border-b border-slate-800 flex items-center gap-3">
          <div className="p-2 rounded-lg bg-emerald-500/15 text-emerald-400">
            <Sprout className="w-6 h-6" />
          </div>
          <div>
            <div className="font-bold text-white leading-tight">FedHydro AI</div>
            <div className="text-[11px] text-slate-400">Flower + FedProx + GRU</div>
          </div>
        </div>

        <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.key}
              onClick={() => setActiveTab(item.key)}
              className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition ${
                activeTab === item.key
                  ? 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/30'
                  : 'text-slate-400 hover:text-white hover:bg-slate-800/70'
              }`}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="p-4 border-t border-slate-800 text-xs space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span>Signed in: <strong className="text-slate-200">{user.username}</strong></span>
            <span className="px-2 py-0.5 rounded bg-slate-800 text-emerald-400 uppercase text-[10px]">
              {user.role}
            </span>
          </div>
          <button
            onClick={handleLogout}
            className="w-full flex items-center justify-center gap-2 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition"
          >
            <LogOut className="w-3.5 h-3.5" />
            Sign Out
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col min-w-0">
        {/* Top Bar */}
        <header className="h-16 px-6 border-b border-slate-800 bg-slate-900/60 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <h2 className="text-lg font-semibold text-white">
              {NAV_ITEMS.find((n) => n.key === activeTab)?.label}
            </h2>
            <span className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs bg-amber-500/10 text-amber-300 border border-amber-500/30">
              <Info className="w-3.5 h-3.5" />
              Simulated Clients (Public Mendeley Datasets)
            </span>
          </div>

          <div className="flex items-center gap-3">
            {clients.length > 0 && (
              <select
                value={selectedClient}
                onChange={(e) => setSelectedClient(e.target.value)}
                className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-sm text-slate-200 focus:outline-none focus:border-emerald-500"
              >
                {clients.map((c) => (
                  <option key={c.client_id} value={c.client_id}>
                    {c.display_name} ({c.crop_type})
                  </option>
                ))}
              </select>
            )}
            <button
              onClick={() => {
                loadCoreData();
                loadClientSpecific();
              }}
              className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition"
              title="Refresh data"
            >
              <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </header>

        {/* Alerts */}
        <div className="px-6 pt-4 space-y-2">
          {errorMsg && (
            <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{errorMsg}</span>
            </div>
          )}
          {actionMsg && (
            <div className="p-3 rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-sm flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 shrink-0" />
              <span>{actionMsg}</span>
            </div>
          )}
        </div>

        {/* Tab Body */}
        <div className="flex-1 p-6 overflow-y-auto space-y-6">
          {/* 1. OVERVIEW */}
          {activeTab === 'overview' && (
            <>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                <StatCard
                  title="Backend & PostgreSQL"
                  value={health?.status === 'healthy' ? 'Healthy' : 'Degraded'}
                  sub={`DB: ${health?.database || 'checking...'}`}
                  icon={<Database className="w-5 h-5 text-emerald-400" />}
                />
                <StatCard
                  title="Global Federated Model"
                  value={health?.global_model_trained ? 'Trained' : 'Not Trained'}
                  sub={
                    health?.training_in_progress
                      ? `Training round ${flStatus?.latest_run?.current_round}/${flStatus?.latest_run?.num_rounds}...`
                      : analytics?.global_metrics.version || 'Run FL training to initialize'
                  }
                  icon={<GitBranch className="w-5 h-5 text-sky-400" />}
                />
                <StatCard
                  title="Simulated Clients"
                  value={`${clients.length} Active`}
                  sub="Isolated local partitions"
                  icon={<Cpu className="w-5 h-5 text-violet-400" />}
                />
                <StatCard
                  title="Nutrient Status"
                  value={optimization?.overall_status?.replace('_', ' ').toUpperCase() || 'N/A'}
                  sub={activeClientObj?.display_name || 'Select a client'}
                  icon={<Droplets className="w-5 h-5 text-amber-400" />}
                />
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
                  <h3 className="font-semibold text-white mb-3">Latest Multi-Horizon Forecast ({selectedClient})</h3>
                  {!forecast?.model_trained ? (
                    <EmptyModelNotice />
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm text-left">
                        <thead className="text-xs text-slate-400 border-b border-slate-800">
                          <tr>
                            <th className="py-2">Horizon</th>
                            <th className="py-2">TDS (ppm)</th>
                            <th className="py-2">pH</th>
                            <th className="py-2">EC (mS/cm)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/70">
                          {forecast.predictions.map((p) => (
                            <tr key={p.step}>
                              <td className="py-2 text-slate-300">+{p.horizon_minutes} min</td>
                              <td className="py-2 font-mono">{p.tds_ppm ?? '—'}</td>
                              <td className="py-2 font-mono">{p.ph ?? '—'}</td>
                              <td className="py-2 font-mono">{p.ec_ms_cm ?? '—'}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
                  <h3 className="font-semibold text-white mb-3">Public Dataset Provenance (CC BY 4.0)</h3>
                  <div className="space-y-3">
                    {datasets.map((d) => (
                      <div key={d.key} className="p-3 rounded-lg bg-slate-950 border border-slate-800 text-xs">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-slate-200">{d.name}</span>
                          <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-400">{d.status}</span>
                        </div>
                        <div className="text-slate-400 mt-1">DOI: {d.doi} · License: {d.license_name}</div>
                        <div className="text-slate-400 mt-1">Features: {d.available_features.join(', ')}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </>
          )}

          {/* 2. HYDROPONIC SYSTEMS */}
          {activeTab === 'systems' && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
              {clients.map((c) => (
                <div key={c.client_id} className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3">
                  <div className="flex items-start justify-between">
                    <div>
                      <h3 className="font-semibold text-white">{c.display_name}</h3>
                      <p className="text-xs text-amber-300">{c.simulation_label}</p>
                    </div>
                    <span className="px-2.5 py-1 rounded-full text-xs bg-slate-800 text-slate-300">{c.crop_type}</span>
                  </div>
                  <div className="text-xs text-slate-400 space-y-1">
                    <p>Client ID: <code className="text-slate-200">{c.client_id}</code> · Dataset: <code className="text-slate-200">{c.dataset_key}</code></p>
                    <p>Chronological Split: Train {c.train_rows} / Val {c.val_rows} / Test {c.test_rows} (Total {c.total_rows})</p>
                    <p>Observed Sensors: <span className="text-emerald-400">{c.observed_features.join(', ')}</span></p>
                  </div>
                  <div className="grid grid-cols-3 gap-2 pt-2 border-t border-slate-800 text-center">
                    <div className="bg-slate-950 p-2 rounded">
                      <div className="text-[11px] text-slate-400">Test MAE</div>
                      <div className="font-mono text-sm text-white">{c.last_mae ?? '—'}</div>
                    </div>
                    <div className="bg-slate-950 p-2 rounded">
                      <div className="text-[11px] text-slate-400">Test RMSE</div>
                      <div className="font-mono text-sm text-white">{c.last_rmse ?? '—'}</div>
                    </div>
                    <div className="bg-slate-950 p-2 rounded">
                      <div className="text-[11px] text-slate-400">Test R²</div>
                      <div className="font-mono text-sm text-white">{c.last_r2 ?? '—'}</div>
                    </div>
                  </div>
                  <div className="flex items-center justify-between pt-2">
                    <span className="text-xs text-slate-400">
                      Local Model: {c.has_local_model ? 'Saved locally' : 'Using global'}
                    </span>
                    <button
                      onClick={() => handlePersonalize(c.client_id)}
                      disabled={!health?.global_model_trained}
                      className="px-3 py-1.5 rounded-lg text-xs font-medium bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white transition"
                    >
                      Personalize Local GRU
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* 3. LIVE MONITORING (HISTORICAL SIMULATION) */}
          {activeTab === 'monitoring' && (
            <div className="space-y-4">
              <div className="p-3 rounded-lg bg-amber-500/10 border border-amber-500/30 text-amber-200 text-xs flex items-center gap-2">
                <Info className="w-4 h-4 shrink-0" />
                <span>{readings?.simulation_notice || 'Historical dataset replay — not live physical hardware measurements.'}</span>
              </div>
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
                <h3 className="font-semibold text-white mb-4">Historical Sensor Telemetry — {readings?.display_name}</h3>
                <div className="h-80">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={readings?.readings || []}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="timestamp" tick={{ fill: '#94a3b8', fontSize: 10 }} tickFormatter={(v) => String(v).slice(5, 16)} />
                      <YAxis yAxisId="left" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                      <YAxis yAxisId="right" orientation="right" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155' }} />
                      <Legend />
                      <Line yAxisId="left" type="monotone" dataKey="tds_ppm" name="TDS (ppm)" stroke="#10b981" dot={false} />
                      <Line yAxisId="right" type="monotone" dataKey="ph" name="pH" stroke="#38bdf8" dot={false} />
                      <Line yAxisId="right" type="monotone" dataKey="ec_ms_cm" name="EC (mS/cm)" stroke="#a78bfa" dot={false} />
                      <Line yAxisId="right" type="monotone" dataKey="water_temp_c" name="Water Temp (°C)" stroke="#f59e0b" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* 4. AI FORECASTING */}
          {activeTab === 'forecasting' && (
            <div className="space-y-5">
              {!forecast?.model_trained ? (
                <EmptyModelNotice />
              ) : (
                <>
                  <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                      <div>
                        <h3 className="font-semibold text-white">GRU Multi-Horizon Forecast ({forecast.client_id})</h3>
                        <p className="text-xs text-slate-400">
                          Model: <code className="text-emerald-400">{forecast.model_version}</code> ({forecast.model_type}) · Step: {forecast.step_minutes} min
                        </p>
                      </div>
                      <span className="text-xs text-slate-400">Available targets: {forecast.observed_features?.join(', ')}</span>
                    </div>
                    <div className="h-72">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={forecast.predictions}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis dataKey="horizon_minutes" tickFormatter={(v) => `+${v}m`} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                          <YAxis yAxisId="left" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                          <YAxis yAxisId="right" orientation="right" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                          <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155' }} />
                          <Legend />
                          <Line yAxisId="left" type="monotone" dataKey="tds_ppm" name="Predicted TDS (ppm)" stroke="#10b981" strokeWidth={2} />
                          <Line yAxisId="right" type="monotone" dataKey="ph" name="Predicted pH" stroke="#38bdf8" strokeWidth={2} />
                          <Line yAxisId="right" type="monotone" dataKey="ec_ms_cm" name="Predicted EC (mS/cm)" stroke="#a78bfa" strokeWidth={2} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </>
              )}
            </div>
          )}

          {/* 5. NUTRIENT OPTIMIZATION */}
          {activeTab === 'optimization' && (
            <div className="space-y-4">
              {optimization?.recommendations.map((rec, idx) => (
                <div key={idx} className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-3">
                      <span className="text-base font-semibold text-white">{rec.parameter}</span>
                      <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/15 text-emerald-300">
                        {rec.action}
                      </span>
                      <span className="px-2 py-0.5 rounded text-xs bg-slate-800 text-slate-300 uppercase">
                        {rec.trigger_mode}
                      </span>
                    </div>
                    <span
                      className={`px-2.5 py-0.5 rounded text-xs font-medium ${
                        rec.severity === 'critical'
                          ? 'bg-rose-500/20 text-rose-300'
                          : rec.severity === 'warning'
                          ? 'bg-amber-500/20 text-amber-300'
                          : 'bg-emerald-500/20 text-emerald-300'
                      }`}
                    >
                      {rec.severity.toUpperCase()}
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-3 text-xs bg-slate-950 p-3 rounded-lg">
                    <div>Current: <strong className="text-white">{rec.current_value ?? '—'}</strong></div>
                    <div>Forecasted: <strong className="text-white">{rec.predicted_value ?? '—'}</strong></div>
                    <div>Target Range: <strong className="text-emerald-400">[{rec.target_min}, {rec.target_max}]</strong></div>
                  </div>
                  <p className="text-sm text-slate-200">{rec.explanation}</p>
                  <p className="text-xs text-slate-400">{rec.dosing_note}</p>
                  <ul className="text-xs text-slate-400 list-disc list-inside space-y-0.5">
                    {rec.safety_constraints.map((sc, i) => (
                      <li key={i}>{sc}</li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
          )}

          {/* 6. FEDERATED LEARNING */}
          {activeTab === 'federated' && (
            <div className="space-y-6">
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <div>
                    <h3 className="font-semibold text-white">Flower + FedProx Training Orchestration</h3>
                    <p className="text-xs text-slate-400">Raw client datasets remain isolated; only GRU parameter updates are aggregated.</p>
                  </div>
                  <button
                    onClick={handleStartTraining}
                    disabled={flStatus?.latest_run?.status === 'running'}
                    className="flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-sm font-medium transition"
                  >
                    <Play className="w-4 h-4" />
                    {flStatus?.latest_run?.status === 'running' ? 'Training in Progress...' : 'Start Federated Training'}
                  </button>
                </div>

                <div className="grid grid-cols-2 md:grid-cols-6 gap-3 text-xs">
                  <label className="space-y-1">
                    <span className="text-slate-400">Rounds</span>
                    <input type="number" min={1} max={50} value={flForm.num_rounds} onChange={(e) => setFlForm({ ...flForm, num_rounds: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-700 text-white" />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">Local Epochs</span>
                    <input type="number" min={1} max={20} value={flForm.local_epochs} onChange={(e) => setFlForm({ ...flForm, local_epochs: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-700 text-white" />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">Batch Size</span>
                    <input type="number" min={8} max={256} value={flForm.batch_size} onChange={(e) => setFlForm({ ...flForm, batch_size: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-700 text-white" />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">Learning Rate</span>
                    <input type="number" step={0.0005} value={flForm.learning_rate} onChange={(e) => setFlForm({ ...flForm, learning_rate: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-700 text-white" />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">FedProx μ</span>
                    <input type="number" step={0.005} value={flForm.proximal_mu} onChange={(e) => setFlForm({ ...flForm, proximal_mu: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-700 text-white" />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">Participation</span>
                    <input type="number" step={0.25} min={0.5} max={1.0} value={flForm.fraction_fit} onChange={(e) => setFlForm({ ...flForm, fraction_fit: Number(e.target.value) })} className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-700 text-white" />
                  </label>
                </div>
              </div>

              <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
                <h3 className="font-semibold text-white mb-3">Communication Rounds & Model Versions</h3>
                {flRounds.length === 0 ? (
                  <p className="text-sm text-slate-400">No federated training rounds recorded yet.</p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left">
                      <thead className="text-slate-400 border-b border-slate-800">
                        <tr>
                          <th className="py-2">Round</th>
                          <th className="py-2">Version Tag</th>
                          <th className="py-2">Test Loss</th>
                          <th className="py-2">Global MAE</th>
                          <th className="py-2">Global RMSE</th>
                          <th className="py-2">Clients</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70">
                        {flRounds.map((r) => (
                          <tr key={r.version_tag}>
                            <td className="py-2">#{r.round_number}</td>
                            <td className="py-2 font-mono text-emerald-400">{r.version_tag}</td>
                            <td className="py-2 font-mono">{r.global_test_loss}</td>
                            <td className="py-2 font-mono">{r.global_mae ?? '—'}</td>
                            <td className="py-2 font-mono">{r.global_rmse ?? '—'}</td>
                            <td className="py-2 text-slate-400">{r.participating_clients.length}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 7. FEEDBACK */}
          {activeTab === 'feedback' && (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <form onSubmit={handleRecordFeedback} className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3">
                <h3 className="font-semibold text-white">Record Actual Observation</h3>
                <p className="text-xs text-slate-400">Compares against latest prediction and appends to local client training buffer.</p>
                <input type="number" step="0.1" placeholder="Actual TDS (ppm)" value={fbForm.actual_tds} onChange={(e) => setFbForm({ ...fbForm, actual_tds: e.target.value })} className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-700 text-sm text-white" />
                <input type="number" step="0.01" placeholder="Actual pH" value={fbForm.actual_ph} onChange={(e) => setFbForm({ ...fbForm, actual_ph: e.target.value })} className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-700 text-sm text-white" />
                <input type="number" step="0.01" placeholder="Actual EC (mS/cm)" value={fbForm.actual_ec} onChange={(e) => setFbForm({ ...fbForm, actual_ec: e.target.value })} className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-700 text-sm text-white" />
                <select value={fbForm.intervention_taken} onChange={(e) => setFbForm({ ...fbForm, intervention_taken: e.target.value })} className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-700 text-sm text-white">
                  <option value="NONE">NONE</option>
                  <option value="ADD_NUTRIENTS">ADD_NUTRIENTS</option>
                  <option value="DILUTE_WATER">DILUTE_WATER</option>
                  <option value="PH_UP">PH_UP</option>
                  <option value="PH_DOWN">PH_DOWN</option>
                </select>
                <textarea placeholder="Notes" value={fbForm.notes} onChange={(e) => setFbForm({ ...fbForm, notes: e.target.value })} className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-700 text-sm text-white" rows={2} />
                <button type="submit" className="w-full py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-medium">
                  Save Feedback
                </button>
              </form>

              <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3">
                <h3 className="font-semibold text-white">Feedback & Prediction Error History</h3>
                {feedbackList.length === 0 ? (
                  <p className="text-sm text-slate-400">No feedback records logged for {selectedClient} yet.</p>
                ) : (
                  <div className="space-y-2 max-h-96 overflow-y-auto">
                    {feedbackList.map((f) => (
                      <div key={f.id} className="p-3 rounded-lg bg-slate-950 border border-slate-800 text-xs space-y-1">
                        <div className="flex justify-between text-slate-400">
                          <span>Intervention: <strong className="text-emerald-400">{f.intervention_taken}</strong></span>
                          <span>{f.timestamp}</span>
                        </div>
                        <div className="text-slate-300">
                          TDS Err: {f.errors.tds_ppm?.abs_error ?? '—'} | pH Err: {f.errors.ph?.abs_error ?? '—'} | EC Err: {f.errors.ec_ms_cm?.abs_error ?? '—'}
                        </div>
                        <div className="text-slate-500 italic">{f.attribution_note}</div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 8. ANALYTICS */}
          {activeTab === 'analytics' && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
                <h3 className="font-semibold text-white mb-4">Per-Client Test Performance (MAE & RMSE)</h3>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={analytics?.per_client_performance || []}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="client_id" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                      <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155' }} />
                      <Legend />
                      <Bar dataKey="mae" name="MAE" fill="#10b981" />
                      <Bar dataKey="rmse" name="RMSE" fill="#38bdf8" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
                <h3 className="font-semibold text-white mb-4">Global Federated Convergence Across Rounds</h3>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={analytics?.round_progression || []}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="round" tickFormatter={(r) => `R${r}`} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                      <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155' }} />
                      <Legend />
                      <Line type="monotone" dataKey="global_test_loss" name="Test Loss (MSE)" stroke="#f59e0b" strokeWidth={2} />
                      <Line type="monotone" dataKey="global_mae" name="Global MAE" stroke="#10b981" strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* 9. SETTINGS */}
          {activeTab === 'settings' && settingsData && (
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-5 max-w-3xl">
              <h3 className="font-semibold text-white">Crop Target Ranges & Forecasting Configuration</h3>
              <div className="grid grid-cols-2 gap-4 text-sm">
                <label className="space-y-1">
                  <span className="text-slate-400">History Window Size (steps)</span>
                  <input
                    type="number"
                    value={settingsData.forecast_window_size}
                    onChange={(e) => setSettingsData({ ...settingsData, forecast_window_size: Number(e.target.value) })}
                    className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-700 text-white"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">Forecast Horizon (steps)</span>
                  <input
                    type="number"
                    value={settingsData.forecast_horizon}
                    onChange={(e) => setSettingsData({ ...settingsData, forecast_horizon: Number(e.target.value) })}
                    className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-700 text-white"
                  />
                </label>
              </div>
              <div className="space-y-3">
                {Object.entries(settingsData.crop_targets).map(([crop, vals]) => (
                  <div key={crop} className="p-3 rounded-lg bg-slate-950 border border-slate-800 text-xs space-y-2">
                    <div className="font-semibold text-emerald-400">{crop}</div>
                    <div className="grid grid-cols-3 gap-2">
                      <div>TDS: [{vals.tds_min}, {vals.tds_max}] ppm</div>
                      <div>pH: [{vals.ph_min}, {vals.ph_max}]</div>
                      <div>EC: [{vals.ec_min}, {vals.ec_max}] mS/cm</div>
                    </div>
                  </div>
                ))}
              </div>
              <button
                onClick={handleSaveSettings}
                className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-medium"
              >
                Save Settings
              </button>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

function StatCard({ title, value, sub, icon }: { title: string; value: string; sub: string; icon: React.ReactNode }) {
  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex items-start justify-between">
      <div>
        <div className="text-xs text-slate-400">{title}</div>
        <div className="text-xl font-bold text-white mt-1">{value}</div>
        <div className="text-xs text-slate-500 mt-1">{sub}</div>
      </div>
      <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800">{icon}</div>
    </div>
  );
}

function EmptyModelNotice() {
  return (
    <div className="p-6 rounded-xl bg-slate-950 border border-slate-800 text-center space-y-2">
      <AlertTriangle className="w-8 h-8 text-amber-400 mx-auto" />
      <h4 className="font-semibold text-white">Model Training Not Completed</h4>
      <p className="text-xs text-slate-400 max-w-md mx-auto">
        No trained global or personalized GRU model is available yet. Go to the <strong>Federated Learning</strong> tab or run{' '}
        <code>scripts/init_system.py</code> to train the global model. Fake predictions are never displayed.
      </p>
    </div>
  );
}
