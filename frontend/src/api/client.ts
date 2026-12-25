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
} from '../types';

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api';

export function getStoredToken(): string | null {
  return localStorage.getItem('fedhydro_token');
}

export function setStoredAuth(token: string, username: string, role: string): void {
  localStorage.setItem('fedhydro_token', token);
  localStorage.setItem('fedhydro_user', JSON.stringify({ username, role }));
}

export function clearStoredAuth(): void {
  localStorage.removeItem('fedhydro_token');
  localStorage.removeItem('fedhydro_user');
}

export function getStoredUser(): { username: string; role: string } | null {
  const raw = localStorage.getItem('fedhydro_user');
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = getStoredToken();
  const headers: Record<string, string> = {
    ...(options.headers as Record<string, string>),
  };
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }
  if (!(options.body instanceof FormData) && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json';
  }

  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (res.status === 401) {
    clearStoredAuth();
    throw new Error('Authentication required');
  }
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(errBody.detail || `Request failed (${res.status})`);
  }
  return res.json();
}

export const api = {
  health: () => request<HealthStatus>('/health'),
  login: async (username: string, password: string) => {
    const form = new URLSearchParams();
    form.append('username', username);
    form.append('password', password);
    const res = await fetch(`${API_BASE}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: form.toString(),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || 'Login failed');
    }
    const data = await res.json();
    setStoredAuth(data.access_token, data.username, data.role);
    return data as { access_token: string; username: string; role: string };
  },
  getDatasets: () => request<DatasetInfo[]>('/datasets'),
  prepareDatasets: () => request('/datasets/prepare', { method: 'POST' }),
  getClients: () => request<HydroponicClientInfo[]>('/clients'),
  getClientReadings: (clientId: string, limit = 96) =>
    request<ClientReadingsResponse>(`/clients/${clientId}/readings?limit=${limit}`),
  personalizeClient: (clientId: string, epochs = 3) =>
    request(`/clients/${clientId}/personalize`, {
      method: 'POST',
      body: JSON.stringify({ epochs, learning_rate: 0.0005 }),
    }),
  getForecast: (clientId: string) => request<ForecastResponse>(`/forecast/${clientId}`),
  getOptimization: (clientId: string) => request<OptimizationResponse>(`/optimize/${clientId}`),
  getFederatedStatus: () => request<FederatedStatus>('/federated/status'),
  getFederatedRounds: () => request<TrainingRoundInfo[]>('/federated/rounds'),
  getModelVersions: () => request<ModelVersionInfo[]>('/federated/models'),
  startFederatedTraining: (payload: {
    num_rounds: number;
    local_epochs: number;
    batch_size: number;
    learning_rate: number;
    proximal_mu: number;
    fraction_fit: number;
  }) =>
    request('/federated/train', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getFeedback: (clientId?: string) =>
    request<FeedbackItem[]>(clientId ? `/feedback?client_id=${clientId}` : '/feedback'),
  recordFeedback: (payload: {
    client_id: string;
    timestamp: string;
    predicted: Record<string, number | null>;
    actual: Record<string, number | null>;
    intervention_taken: string;
    notes: string;
  }) =>
    request('/feedback', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getAnalytics: () => request<AnalyticsResponse>('/analytics'),
  getSettings: () => request<SystemSettingsData>('/settings'),
  updateSettings: (payload: Partial<SystemSettingsData>) =>
    request('/settings', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
};
