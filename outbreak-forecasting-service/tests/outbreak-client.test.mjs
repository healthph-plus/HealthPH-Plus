import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import test from 'node:test';
import { createOutbreakClient, OutbreakClientError, isForecastResponse } from '../examples/outbreak-client.mjs';

const observations = Array.from({ length: 77 }, (_, index) => {
  const day = new Date('2025-09-01T00:00:00Z');
  day.setUTCDate(day.getUTCDate() + index);
  return { date: day.toISOString().slice(0, 10), disease_label: 'AURI', post_count: 0, eligible_post_count: 100 };
});

function fixture() {
  return {
    origin_date: '2025-11-16', timezone: 'Asia/Manila', horizon_days: 7, history_days: 77,
    forecast_version: `sha256:${'a'.repeat(64)}`, input_fingerprint: `sha256:${'b'.repeat(64)}`,
    results: [{
      disease_label: 'AURI', model: 'zero', validation_mae: 0, validation_rmse: 0,
      candidate_metrics: ['zero', 'last_value', 'seasonal_naive_7', 'mean_7'].map((model) => ({ model, mae: 0, rmse: 0, n: 21 })),
      forecast: Array.from({ length: 7 }, (_, index) => ({ date: `2025-11-${17 + index}`, predicted_post_count: 0 })),
      surge: { flag: false, rule: 'weekly_mean_plus_2_sample_sd_v1', interpretation: 'Sampled signal',
        historical_week_totals: Array(8).fill(0), historical_week_mean: 0, historical_week_std: 0,
        threshold: 0, predicted_week_total: 0 }, diagnostics: [],
    }],
  };
}

async function server(t, handler) {
  const app = createServer(handler);
  await new Promise((resolve) => app.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise((resolve) => { app.closeAllConnections(); app.close(resolve); }));
  return `http://127.0.0.1:${app.address().port}`;
}

test('sends observation envelope and accepts a consistent response', async (t) => {
  const serviceUrl = await server(t, async (request, response) => {
    assert.equal(request.url, '/v1/outbreak/forecast');
    assert.equal(request.method, 'POST');
    let body = '';
    for await (const chunk of request) body += chunk;
    assert.deepEqual(JSON.parse(body), { observations });
    response.setHeader('Content-Type', 'application/json');
    response.end(JSON.stringify(fixture()));
  });
  assert.deepEqual(await createOutbreakClient({ serviceUrl }).forecast(observations), fixture());
});

test('rejects mismatched dates, models, metrics, labels, totals and flags', () => {
  const mutations = [
    (data) => { data.origin_date = '2025-02-30'; },
    (data) => { data.results[0].forecast[0].date = '2025-11-18'; },
    (data) => { data.results[0].forecast.pop(); },
    (data) => { data.results[0].forecast[0].predicted_post_count = -1; },
    (data) => { data.results[0].forecast[0].predicted_post_count = Infinity; },
    (data) => { data.results[0].model = 'unknown'; },
    (data) => { data.results[0].validation_mae = 3; },
    (data) => { data.results[0].candidate_metrics[0].model = 'mean_7'; },
    (data) => { data.results[0].surge.flag = true; },
    (data) => { data.results[0].surge.threshold = 5; },
    (data) => { data.results[0].surge.predicted_week_total = 5; },
    (data) => { data.results[0].surge.historical_week_totals[0] = 10; },
    (data) => { data.forecast_version = 'unknown'; },
    (data) => { data.results[0].disease_label = 'TB'; },
    (data) => { data.history_days = 78; },
    (data) => { data.results.push(structuredClone(data.results[0])); },
    (data) => { data.results[0].diagnostics = [{ code: 'UNKNOWN' }]; },
  ];
  assert.equal(isForecastResponse(fixture(), observations), true);
  for (const mutate of mutations) {
    const data = fixture();
    mutate(data);
    assert.equal(isForecastResponse(data, observations), false);
  }
});

test('reports HTTP errors with server details', async (t) => {
  const serviceUrl = await server(t, (_, response) => {
    response.writeHead(422, { 'Content-Type': 'application/json' });
    response.end(JSON.stringify({ detail: 'incomplete history' }));
  });
  await assert.rejects(createOutbreakClient({ serviceUrl }).forecast(observations), (error) => {
    assert.ok(error instanceof OutbreakClientError);
    assert.equal(error.code, 'HTTP_ERROR');
    assert.equal(error.status, 422);
    assert.equal(error.details.detail, 'incomplete history');
    return true;
  });
});

test('malformed success JSON produces INVALID_RESPONSE', async (t) => {
  const serviceUrl = await server(t, (_, response) => response.end('{'));
  await assert.rejects(createOutbreakClient({ serviceUrl }).forecast(observations), { code: 'INVALID_RESPONSE' });
});

test('timeout includes response body reading', async (t) => {
  const serviceUrl = await server(t, (_, response) => {
    response.writeHead(200, { 'Content-Type': 'application/json' });
    response.write('{');
  });
  await assert.rejects(createOutbreakClient({ serviceUrl, timeoutMs: 50 }).forecast(observations), { code: 'TIMEOUT' });
});

test('closed service produces CONNECTION_ERROR', async () => {
  const app = createServer();
  await new Promise((resolve) => app.listen(0, '127.0.0.1', resolve));
  const serviceUrl = `http://127.0.0.1:${app.address().port}`;
  await new Promise((resolve) => app.close(resolve));
  await assert.rejects(createOutbreakClient({ serviceUrl }).forecast(observations), { code: 'CONNECTION_ERROR' });
});

test('validates client options', () => {
  assert.throws(() => createOutbreakClient({ serviceUrl: 'file:///tmp/x' }), TypeError);
  for (const timeoutMs of [0, -1, 1.5, 2 ** 31]) assert.throws(() => createOutbreakClient({ timeoutMs }), TypeError);
});

test('real service matches the accepted contract', { skip: process.env.HEALTHPH_TEST_REAL_SERVICE !== '1' }, async () => {
  const result = await createOutbreakClient().forecast(observations);
  assert.equal(result.results[0].model, 'zero');
  assert.equal(result.results[0].surge.flag, false);
});

test('real service returns four aligned seasonal forecasts', { skip: process.env.HEALTHPH_TEST_REAL_SERVICE !== '1' }, async () => {
  const rows = LABELS_FOR_TEST.flatMap((label) => observations.map((row, index) => ({
    ...row, disease_label: label, post_count: index % 7 + 1,
  })));
  const result = await createOutbreakClient().forecast(rows);
  assert.deepEqual(result.results.map((row) => row.disease_label), LABELS_FOR_TEST);
  for (const row of result.results) {
    assert.equal(row.model, 'seasonal_naive_7');
    assert.deepEqual(row.forecast.map((day) => day.predicted_post_count), [1, 2, 3, 4, 5, 6, 7]);
  }
});

const LABELS_FOR_TEST = ['AURI', 'PN', 'TB', 'COVID'];
