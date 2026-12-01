import { pathToFileURL } from 'node:url';

const LABELS = ['AURI', 'PN', 'TB', 'COVID'];
const BASELINES = ['zero', 'last_value', 'seasonal_naive_7', 'mean_7'];
const MODELS = [...BASELINES, 'ets_add_damped_weekly', 'prophet'];
const DIAGNOSTICS = ['ETS_EXCLUDED', 'ETS_REFIT_FALLBACK', 'PROPHET_EXCLUDED', 'PROPHET_REFIT_FALLBACK'];
const hash = (value) => typeof value === 'string' && /^sha256:[0-9a-f]{64}$/.test(value);
const nonnegative = (value) => typeof value === 'number' && Number.isFinite(value) && value >= 0;
const close = (a, b) => Math.abs(a - b) <= 1e-10 * Math.max(1, Math.abs(a), Math.abs(b));
function calendarDay(value) {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const parsed = new Date(`${value}T00:00:00Z`);
  return Number.isFinite(parsed.getTime()) && parsed.toISOString().slice(0, 10) === value;
}

export class OutbreakClientError extends Error {
  constructor(message, { code, status, details, cause } = {}) {
    super(message, { cause });
    this.name = 'OutbreakClientError';
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

export function isForecastResponse(data, observations, requestedModel = 'auto') {
  if (requestedModel !== 'auto' && requestedModel !== 'prophet') return false;
  if (!data || !calendarDay(data.origin_date) || data.timezone !== 'Asia/Manila'
      || data.horizon_days !== 7 || !Number.isInteger(data.history_days)
      || data.history_days < 77 || data.history_days > 366
      || !hash(data.forecast_version) || !hash(data.input_fingerprint)
      || !Array.isArray(data.results) || data.results.length < 1 || data.results.length > 4) return false;
  const labels = data.results.map((row) => row?.disease_label);
  if (new Set(labels).size !== labels.length || labels.some((label) => !LABELS.includes(label))) return false;
  if (observations) {
    const expectedLabels = new Set(observations.map((row) => row.disease_label));
    const dates = new Set(observations.map((row) => row.date));
    if (labels.length !== expectedLabels.size || labels.some((label) => !expectedLabels.has(label))
        || dates.size !== data.history_days || [...dates].sort().at(-1) !== data.origin_date) return false;
  }
  return data.results.every((row) => {
    if (!MODELS.includes(row.model) || (requestedModel !== 'auto' && row.model !== requestedModel)
        || !nonnegative(row.validation_mae) || !nonnegative(row.validation_rmse)
        || !Array.isArray(row.candidate_metrics) || row.candidate_metrics.length < BASELINES.length
        || row.candidate_metrics.length > MODELS.length || !Array.isArray(row.forecast) || row.forecast.length !== 7
        || !Array.isArray(row.diagnostics)) return false;
    const metrics = row.candidate_metrics;
    if (new Set(metrics.map((item) => item?.model)).size !== metrics.length
        || !BASELINES.every((model) => metrics.some((item) => item?.model === model))
        || !metrics.every((item) => item && MODELS.includes(item.model) && item.n === 21
          && nonnegative(item.mae) && nonnegative(item.rmse))) return false;
    const selected = metrics.find((item) => item.model === row.model);
    if (!selected || selected.mae !== row.validation_mae || selected.rmse !== row.validation_rmse) return false;
    if (!row.diagnostics.every((item) => item && DIAGNOSTICS.includes(item.code)
        && typeof item.stage === 'string' && typeof item.reason === 'string')) return false;
    if (!row.forecast.every((item, index) => {
      const expected = new Date(`${data.origin_date}T00:00:00Z`);
      expected.setUTCDate(expected.getUTCDate() + index + 1);
      return item && item.date === expected.toISOString().slice(0, 10) && nonnegative(item.predicted_post_count);
    })) return false;
    const surge = row.surge;
    if (!surge || typeof surge.flag !== 'boolean' || surge.rule !== 'weekly_mean_plus_2_sample_sd_v1'
        || typeof surge.interpretation !== 'string' || !Array.isArray(surge.historical_week_totals)
        || surge.historical_week_totals.length !== 8 || !surge.historical_week_totals.every(nonnegative)
        || !['historical_week_mean', 'historical_week_std', 'threshold', 'predicted_week_total']
          .every((field) => nonnegative(surge[field]))) return false;
    const mean = surge.historical_week_totals.reduce((a, b) => a + b, 0) / 8;
    const std = Math.sqrt(surge.historical_week_totals.reduce((sum, value) => sum + (value - mean) ** 2, 0) / 7);
    return close(mean, surge.historical_week_mean) && close(std, surge.historical_week_std)
      && close(mean + 2 * std, surge.threshold)
      && close(row.forecast.reduce((sum, day) => sum + day.predicted_post_count, 0), surge.predicted_week_total)
      && surge.flag === (surge.predicted_week_total > surge.threshold);
  });
}

export function createOutbreakClient({
  serviceUrl = process.env.HEALTHPH_OUTBREAK_URL ?? 'http://127.0.0.1:8004',
  timeoutMs = 30_000,
} = {}) {
  const base = new URL(serviceUrl);
  if (!['http:', 'https:'].includes(base.protocol)) throw new TypeError('serviceUrl must use HTTP or HTTPS');
  if (!Number.isInteger(timeoutMs) || timeoutMs <= 0 || timeoutMs > 2_147_483_647) {
    throw new TypeError('timeoutMs must be a positive 32-bit integer');
  }
  return {
    async forecast(observations, { model } = {}) {
      if (model !== undefined && model !== 'auto' && model !== 'prophet') {
        throw new TypeError("model must be 'auto' or 'prophet'");
      }
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const response = await fetch(new URL('/v1/outbreak/forecast', base), {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ observations, model }), signal: controller.signal,
        });
        const body = await response.text();
        let data;
        try { data = JSON.parse(body); } catch { /* Classify HTTP and protocol failures below. */ }
        if (!response.ok) {
          throw new OutbreakClientError(`Forecasting service returned HTTP ${response.status}`, {
            code: 'HTTP_ERROR', status: response.status, details: data ?? body,
          });
        }
        if (!isForecastResponse(data, observations, model)) {
          throw new OutbreakClientError('Forecasting service returned an invalid response', {
            code: 'INVALID_RESPONSE', status: response.status,
          });
        }
        return data;
      } catch (error) {
        if (error instanceof OutbreakClientError) throw error;
        if (controller.signal.aborted) {
          throw new OutbreakClientError(`Forecasting request timed out after ${timeoutMs} ms`, {
            code: 'TIMEOUT', cause: error,
          });
        }
        throw new OutbreakClientError('Could not connect to or read from the forecasting service', {
          code: 'CONNECTION_ERROR', cause: error,
        });
      } finally {
        clearTimeout(timer);
      }
    },
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { readFile } = await import('node:fs/promises');
  try {
    if (!process.argv[2]) throw new Error('Usage: node examples/outbreak-client.mjs request.json');
    const { observations, model } = JSON.parse(await readFile(process.argv[2], 'utf8'));
    console.log(JSON.stringify(await createOutbreakClient().forecast(observations, { model }), null, 2));
  } catch (error) {
    console.error(`${error.code ?? error.name}: ${error.message}`);
    process.exitCode = 1;
  }
}
