import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { createOutbreakClient, OutbreakClientError, isForecastResponse } from '../examples/outbreak-client.mjs';

function dailyObservations(days, start) {
  return Array.from({ length: days }, (_, index) => {
    const day = new Date(start);
    day.setUTCDate(day.getUTCDate() + index);
    return { date: day.toISOString().slice(0, 10), disease_label: 'AURI', post_count: 0, eligible_post_count: 100 };
  });
}
const observations = dailyObservations(77, '2025-09-01T00:00:00Z');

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

test('sends explicit modes and accepts six candidates with matching selected metrics', async (t) => {
  const data = fixture();
  const row = data.results[0];
  row.candidate_metrics.push({ model: 'ets_add_damped_weekly', mae: 1, rmse: 2, n: 21 },
    { model: 'prophet', mae: 2, rmse: 3, n: 21 });
  const serviceUrl = await server(t, async (request, response) => {
    let body = '';
    for await (const chunk of request) body += chunk;
    const parsed = JSON.parse(body);
    assert.deepEqual(parsed.observations, observations);
    assert.ok(['auto', 'prophet'].includes(parsed.model));
    if (parsed.model === 'prophet') Object.assign(row, { model: 'prophet', validation_mae: 2, validation_rmse: 3 });
    response.end(JSON.stringify(data));
  });
  const client = createOutbreakClient({ serviceUrl });
  for (const [model, expected] of [['auto', 'zero'], ['prophet', 'prophet']]) {
    const result = await client.forecast(observations, { model });
    assert.equal(result.results[0].model, expected);
    assert.equal(result.results[0].candidate_metrics.length, 6);
  }
});

test('rejects a successful baseline response to an explicit Prophet request', async (t) => {
  const serviceUrl = await server(t, (_, response) => response.end(JSON.stringify(fixture())));
  await assert.rejects(createOutbreakClient({ serviceUrl }).forecast(observations, { model: 'prophet' }),
    { code: 'INVALID_RESPONSE' });
});

test('CLI forwards the requested model from a JSON file', async (t) => {
  const directory = await mkdtemp(join(tmpdir(), 'healthph-outbreak-client-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const input = join(directory, 'request.json');
  await writeFile(input, JSON.stringify({ observations, model: 'prophet' }));
  const serviceUrl = await server(t, async (request, response) => {
    let body = '';
    for await (const chunk of request) body += chunk;
    assert.equal(JSON.parse(body).model, 'prophet');
    const data = fixture();
    data.results[0].model = 'prophet';
    data.results[0].candidate_metrics.push({ model: 'prophet', mae: 0, rmse: 0, n: 21 });
    response.end(JSON.stringify(data));
  });
  const cli = fileURLToPath(new URL('../examples/outbreak-client.mjs', import.meta.url));
  const { stdout } = await promisify(execFile)(process.execPath, [cli, input], {
    env: { ...process.env, HEALTHPH_OUTBREAK_URL: serviceUrl },
  });
  assert.equal(JSON.parse(stdout).results[0].model, 'prophet');
});

test('rejects unsupported model values before making a request', async () => {
  for (const model of ['ets_add_damped_weekly', 'Prophet', '', null, 1]) {
    await assert.rejects(createOutbreakClient().forecast(observations, { model }), TypeError);
  }
});

test('accepts automatic Prophet exclusion and refit fallback diagnostics', () => {
  for (const [stage, code] of [['validation', 'PROPHET_EXCLUDED'], ['refit', 'PROPHET_REFIT_FALLBACK']]) {
    const data = fixture();
    if (stage === 'refit') data.results[0].candidate_metrics.push({ model: 'prophet', mae: 0, rmse: 0, n: 21 });
    data.results[0].diagnostics = [{ code, stage, reason: 'RuntimeError' }];
    assert.equal(isForecastResponse(data, observations), true);
  }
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
    response.end(JSON.stringify({ detail: 'Prophet could not fit AURI during refit.' }));
  });
  await assert.rejects(createOutbreakClient({ serviceUrl }).forecast(observations, { model: 'prophet' }), (error) => {
    assert.ok(error instanceof OutbreakClientError);
    assert.equal(error.code, 'HTTP_ERROR');
    assert.equal(error.status, 422);
    assert.equal(error.details.detail, 'Prophet could not fit AURI during refit.');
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

for (const days of [77, 366]) {
  test(`real service forecasts four diseases with ${days} days of history`, {
    skip: process.env.HEALTHPH_TEST_REAL_SERVICE !== '1',
  }, async (t) => {
    const labels = ['AURI', 'PN', 'TB', 'COVID'];
    const history = dailyObservations(days, '2024-01-01T00:00:00Z');
    const rows = labels.flatMap((label) => history.map((row, index) => ({
      ...row, disease_label: label, post_count: index % 7 + 1,
    })));
    const client = createOutbreakClient();
    const start = performance.now();
    const result = await client.forecast(rows);
    const afterAuto = performance.now();
    const forced = await client.forecast(rows, { model: 'prophet' });
    t.diagnostic(`Four-disease HTTP request, ${days} days: auto ${Math.round(afterAuto - start)} ms, ` +
      `prophet ${Math.round(performance.now() - afterAuto)} ms`);
    assert.deepEqual(result.results.map((row) => row.disease_label), labels);
    assert.equal(forced.input_fingerprint, result.input_fingerprint);
    const expected = Array.from({ length: 7 }, (_, step) => (days + step) % 7 + 1);
    for (const [index, row] of result.results.entries()) {
      assert.equal(row.model, 'seasonal_naive_7');
      assert.deepEqual(row.forecast.map((day) => day.predicted_post_count), expected);
      assert.equal(forced.results[index].model, 'prophet');
      assert.deepEqual(forced.results[index].candidate_metrics, row.candidate_metrics);
    }
  });
}
