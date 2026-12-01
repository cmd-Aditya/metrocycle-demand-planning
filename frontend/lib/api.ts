export type HorizonOption = 7 | 14 | 30;

export type ModelOption =
  | "seasonal_naive"
  | "moving_average_7"
  | "ridge"
  | "hgbr";

export type ScenarioOption = "lower" | "base" | "higher";

export const MODEL_LABELS: Record<ModelOption, string> = {
  seasonal_naive: "Seasonal Naive",
  moving_average_7: "7-Day Moving Avg",
  ridge: "Ridge Regression",
  hgbr: "HistGradientBoosting",
};

export const SCENARIO_LABELS: Record<ScenarioOption, string> = {
  lower: "Lower (0.90x)",
  base: "Base (1.00x)",
  higher: "Higher (1.10x)",
};

export interface HealthResponse {
  status: "ok";
}

export interface TimeSeriesPoint {
  date: string;
  value: number;
}

export interface MetricsSummary {
  mae: number;
  rmse: number;
  wape: number;
}

export interface ForecastResponse {
  model: ModelOption;
  selected_model: ModelOption;
  horizon: HorizonOption;
  scenario: ScenarioOption;
  historical: TimeSeriesPoint[];
  forecast: TimeSeriesPoint[];
  metrics: MetricsSummary;
}

export interface CapacityRow {
  date: string;
  forecast_demand: number;
  units_required: number;
}

export interface CapacitySummary {
  scenario: ScenarioOption;
  demand_multiplier: number;
  rentals_per_unit: number;
  total_demand: number;
  mean_demand: number;
  peak_demand: number;
  total_units: number;
  mean_units: number;
  peak_units: number;
}

export interface CapacityResponse {
  model: ModelOption;
  selected_model: ModelOption;
  horizon: HorizonOption;
  scenario: ScenarioOption;
  rows: CapacityRow[];
  summary: CapacitySummary;
}

export interface ForecastParams {
  horizon: HorizonOption;
  model?: ModelOption;
  scenario?: ScenarioOption;
}

export interface CapacityParams {
  horizon: HorizonOption;
  scenario: ScenarioOption;
  model?: ModelOption;
}

export interface UploadResponse {
  status: "ok";
  message: string;
  filename: string;
  rows_loaded: number;
  date_start: string;
  date_end: string;
  selected_model: ModelOption;
}

export interface ResetResponse {
  status: "ok";
  message: string;
  selected_model: ModelOption;
}

export interface IsoDateParts {
  year: number;
  monthIndex: number;
  day: number;
}

export function parseIsoDateParts(isoDate: string): IsoDateParts | null {
  const parts = isoDate.split("-");
  if (parts.length !== 3) {
    return null;
  }
  const year = Number(parts[0]);
  const monthIndex = Number(parts[1]) - 1;
  const day = Number(parts[2]);
  if (
    !Number.isInteger(year) ||
    !Number.isInteger(monthIndex) ||
    monthIndex < 0 ||
    monthIndex > 11 ||
    !Number.isInteger(day) ||
    day < 1 ||
    day > 31
  ) {
    return null;
  }
  return { year, monthIndex, day };
}

export class ApiError extends Error {
  readonly status: number;
  readonly endpoint: string;
  readonly detail?: string;
  readonly errors?: string[];

  constructor(
    message: string,
    options: {
      status: number;
      endpoint: string;
      detail?: string;
      errors?: string[];
    },
  ) {
    super(message);
    this.name = "ApiError";
    this.status = options.status;
    this.endpoint = options.endpoint;
    this.detail = options.detail;
    this.errors = options.errors;
    Object.setPrototypeOf(this, ApiError.prototype);
  }
}

export function isAbortError(err: unknown): boolean {
  return (
    typeof err === "object" &&
    err !== null &&
    "name" in err &&
    (err as { name?: unknown }).name === "AbortError"
  );
}

const DEFAULT_API_BASE_URL = "http://localhost:8000";

const VALID_HORIZONS = new Set<HorizonOption>([7, 14, 30]);
const VALID_MODELS = new Set<ModelOption>([
  "seasonal_naive",
  "moving_average_7",
  "ridge",
  "hgbr",
]);
const VALID_SCENARIOS = new Set<ScenarioOption>(["lower", "base", "higher"]);

export function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.trim();
  const raw =
    configured && configured.length > 0 ? configured : DEFAULT_API_BASE_URL;
  return raw.replace(/\/+$/, "");
}

function invalidResponse(
  endpoint: string,
  message: string,
  detail?: string,
): ApiError {
  return new ApiError(`Invalid API response from ${endpoint}: ${message}`, {
    status: 200,
    endpoint,
    detail: detail ?? message,
  });
}

function readRecord(
  value: unknown,
  endpoint: string,
  fieldName: string,
): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw invalidResponse(endpoint, `${fieldName} must be an object`, fieldName);
  }
  return value as Record<string, unknown>;
}

function readArray(
  value: unknown,
  endpoint: string,
  fieldName: string,
): unknown[] {
  if (!Array.isArray(value)) {
    throw invalidResponse(endpoint, `${fieldName} must be an array`, fieldName);
  }
  return value;
}

function readString(
  obj: Record<string, unknown>,
  key: string,
  endpoint: string,
): string {
  const value = obj[key];
  if (typeof value !== "string" || value.length === 0) {
    throw invalidResponse(
      endpoint,
      `missing or invalid non-empty string "${key}"`,
      key,
    );
  }
  return value;
}

function readNumber(
  obj: Record<string, unknown>,
  key: string,
  endpoint: string,
): number {
  const value = obj[key];
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw invalidResponse(
      endpoint,
      `missing or invalid finite number "${key}"`,
      key,
    );
  }
  return value;
}

function readInteger(
  obj: Record<string, unknown>,
  key: string,
  endpoint: string,
): number {
  const value = readNumber(obj, key, endpoint);
  if (!Number.isInteger(value)) {
    throw invalidResponse(endpoint, `"${key}" must be an integer`, key);
  }
  return value;
}

function readHorizon(
  obj: Record<string, unknown>,
  key: string,
  endpoint: string,
): HorizonOption {
  const value = obj[key];
  if (typeof value !== "number" || !VALID_HORIZONS.has(value as HorizonOption)) {
    throw invalidResponse(endpoint, `invalid horizon "${key}"`, key);
  }
  return value as HorizonOption;
}

function readModel(
  obj: Record<string, unknown>,
  key: string,
  endpoint: string,
): ModelOption {
  const value = obj[key];
  if (typeof value !== "string" || !VALID_MODELS.has(value as ModelOption)) {
    throw invalidResponse(endpoint, `invalid model "${key}"`, key);
  }
  return value as ModelOption;
}

function readScenario(
  obj: Record<string, unknown>,
  key: string,
  endpoint: string,
): ScenarioOption {
  const value = obj[key];
  if (
    typeof value !== "string" ||
    !VALID_SCENARIOS.has(value as ScenarioOption)
  ) {
    throw invalidResponse(endpoint, `invalid scenario "${key}"`, key);
  }
  return value as ScenarioOption;
}

function parseTimeSeriesList(
  value: unknown,
  endpoint: string,
  fieldName: string,
): TimeSeriesPoint[] {
  const items = readArray(value, endpoint, fieldName);
  return items.map((item, index) => {
    const obj = readRecord(item, endpoint, `${fieldName}[${index}]`);
    return {
      date: readString(obj, "date", endpoint),
      value: readNumber(obj, "value", endpoint),
    };
  });
}

function parseMetricsSummary(value: unknown, endpoint: string): MetricsSummary {
  const obj = readRecord(value, endpoint, "metrics");
  return {
    mae: readNumber(obj, "mae", endpoint),
    rmse: readNumber(obj, "rmse", endpoint),
    wape: readNumber(obj, "wape", endpoint),
  };
}

function parseCapacityRows(value: unknown, endpoint: string): CapacityRow[] {
  const items = readArray(value, endpoint, "rows");
  return items.map((item, index) => {
    const obj = readRecord(item, endpoint, `rows[${index}]`);
    return {
      date: readString(obj, "date", endpoint),
      forecast_demand: readNumber(obj, "forecast_demand", endpoint),
      units_required: readInteger(obj, "units_required", endpoint),
    };
  });
}

function parseCapacitySummary(
  value: unknown,
  endpoint: string,
): CapacitySummary {
  const obj = readRecord(value, endpoint, "summary");
  return {
    scenario: readScenario(obj, "scenario", endpoint),
    demand_multiplier: readNumber(obj, "demand_multiplier", endpoint),
    rentals_per_unit: readNumber(obj, "rentals_per_unit", endpoint),
    total_demand: readNumber(obj, "total_demand", endpoint),
    mean_demand: readNumber(obj, "mean_demand", endpoint),
    peak_demand: readNumber(obj, "peak_demand", endpoint),
    total_units: readInteger(obj, "total_units", endpoint),
    mean_units: readNumber(obj, "mean_units", endpoint),
    peak_units: readInteger(obj, "peak_units", endpoint),
  };
}

function parseHealthResponse(raw: unknown, endpoint: string): HealthResponse {
  const obj = readRecord(raw, endpoint, "health");
  if (obj.status !== "ok") {
    throw invalidResponse(endpoint, 'expected { status: "ok" }', "status");
  }
  return { status: "ok" };
}

function parseForecastResponse(
  raw: unknown,
  endpoint: string,
): ForecastResponse {
  const obj = readRecord(raw, endpoint, "forecast payload");
  return {
    model: readModel(obj, "model", endpoint),
    selected_model: readModel(obj, "selected_model", endpoint),
    horizon: readHorizon(obj, "horizon", endpoint),
    scenario: readScenario(obj, "scenario", endpoint),
    historical: parseTimeSeriesList(obj.historical, endpoint, "historical"),
    forecast: parseTimeSeriesList(obj.forecast, endpoint, "forecast"),
    metrics: parseMetricsSummary(obj.metrics, endpoint),
  };
}

function parseCapacityResponse(
  raw: unknown,
  endpoint: string,
): CapacityResponse {
  const obj = readRecord(raw, endpoint, "capacity payload");
  const rawRows = obj.rows ?? obj.plan;

  return {
    model: readModel(obj, "model", endpoint),
    selected_model: readModel(obj, "selected_model", endpoint),
    horizon: readHorizon(obj, "horizon", endpoint),
    scenario: readScenario(obj, "scenario", endpoint),
    rows: parseCapacityRows(rawRows, endpoint),
    summary: parseCapacitySummary(obj.summary, endpoint),
  };
}

function parseUploadResponse(raw: unknown, endpoint: string): UploadResponse {
  const obj = readRecord(raw, endpoint, "upload payload");
  if (obj.status !== "ok") {
    throw invalidResponse(endpoint, 'expected { status: "ok" }', "status");
  }
  return {
    status: "ok",
    message: readString(obj, "message", endpoint),
    filename: readString(obj, "filename", endpoint),
    rows_loaded: readInteger(obj, "rows_loaded", endpoint),
    date_start: readString(obj, "date_start", endpoint),
    date_end: readString(obj, "date_end", endpoint),
    selected_model: readModel(obj, "selected_model", endpoint),
  };
}

function parseResetResponse(raw: unknown, endpoint: string): ResetResponse {
  const obj = readRecord(raw, endpoint, "reset payload");
  if (obj.status !== "ok") {
    throw invalidResponse(endpoint, 'expected { status: "ok" }', "status");
  }
  return {
    status: "ok",
    message: readString(obj, "message", endpoint),
    selected_model: readModel(obj, "selected_model", endpoint),
  };
}

interface ExtractedErrorPayload {
  detail?: string;
  errors?: string[];
}

async function extractErrorPayload(
  response: Response,
): Promise<ExtractedErrorPayload> {
  try {
    const body: unknown = await response.json();
    if (typeof body === "object" && body !== null && !Array.isArray(body)) {
      const record = body as Record<string, unknown>;
      let detail: string | undefined;
      if ("detail" in record) {
        if (typeof record.detail === "string") {
          detail = record.detail;
        } else if (record.detail !== undefined) {
          detail = JSON.stringify(record.detail);
        }
      }

      let errors: string[] | undefined;
      if (Array.isArray(record.errors)) {
        const cleaned = record.errors.filter(
          (item): item is string =>
            typeof item === "string" && item.trim().length > 0,
        );
        if (cleaned.length > 0) {
          errors = cleaned;
        }
      }

      if (detail !== undefined || errors !== undefined) {
        return {
          detail: detail ?? (response.statusText || undefined),
          errors,
        };
      }
    }
  } catch {
    // Non-JSON error bodies fall back to status text.
  }
  return { detail: response.statusText || undefined };
}

async function requestJson<T>(
  endpointPath: string,
  parser: (raw: unknown, endpoint: string) => T,
  init?: RequestInit,
  signal?: AbortSignal,
): Promise<T> {
  const baseUrl = getApiBaseUrl();
  const url = `${baseUrl}${endpointPath}`;
  let response: Response;

  try {
    response = await fetch(url, {
      method: "GET",
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.headers ?? {}),
      },
      signal,
    });
  } catch (err) {
    if (signal?.aborted || isAbortError(err)) {
      throw err;
    }
    const reason =
      err instanceof Error ? err.message : "Network request failed";
    throw new ApiError(
      `Unable to reach MetroCycle API at ${baseUrl} (${reason})`,
      { status: 0, endpoint: endpointPath, detail: reason },
    );
  }

  if (!response.ok) {
    const { detail, errors } = await extractErrorPayload(response);
    const suffix = detail ? `: ${detail}` : "";
    throw new ApiError(
      `API request failed with HTTP ${response.status}${suffix}`,
      { status: response.status, endpoint: endpointPath, detail, errors },
    );
  }

  let payload: unknown;
  try {
    payload = await response.json();
  } catch (err) {
    if (signal?.aborted || isAbortError(err)) {
      throw err;
    }
    const reason =
      err instanceof Error ? err.message : "Invalid JSON response";
    throw new ApiError(`Failed to parse JSON from ${endpointPath}: ${reason}`, {
      status: response.status,
      endpoint: endpointPath,
      detail: reason,
    });
  }

  return parser(payload, endpointPath);
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson("/api/health", parseHealthResponse, undefined, signal);
}

export function fetchForecast(
  params: ForecastParams,
  signal?: AbortSignal,
): Promise<ForecastResponse> {
  const query = new URLSearchParams({
    horizon: String(params.horizon),
  });
  if (params.model !== undefined) {
    query.set("model", params.model);
  }
  if (params.scenario !== undefined) {
    query.set("scenario", params.scenario);
  }
  return requestJson(
    `/api/forecast?${query.toString()}`,
    parseForecastResponse,
    undefined,
    signal,
  );
}

export function fetchCapacity(
  params: CapacityParams,
  signal?: AbortSignal,
): Promise<CapacityResponse> {
  const query = new URLSearchParams({
    horizon: String(params.horizon),
    scenario: params.scenario,
  });
  if (params.model !== undefined) {
    query.set("model", params.model);
  }
  return requestJson(
    `/api/capacity?${query.toString()}`,
    parseCapacityResponse,
    undefined,
    signal,
  );
}

export function uploadDataset(
  file: File,
  signal?: AbortSignal,
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson(
    "/api/upload",
    parseUploadResponse,
    {
      method: "POST",
      body: formData,
    },
    signal,
  );
}

export function resetDataset(signal?: AbortSignal): Promise<ResetResponse> {
  return requestJson(
    "/api/reset",
    parseResetResponse,
    {
      method: "POST",
    },
    signal,
  );
}
