const assert = require('node:assert/strict');
const { mkdtemp, realpath, rm } = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');
const { setTimeout: delay } = require('node:timers/promises');
const { startSidecar } = require('./sidecar.cjs');

const root = path.resolve(__dirname, '..');
const python = process.env.PEITHO_TEST_PYTHON || path.join(root, '.venv',
  process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');

test('the Electron main launcher verifies identity, imports, and stops the sidecar', async () => {
  const temporaryRoot = await realpath(os.tmpdir());
  const workspace = await realpath(await mkdtemp(path.join(temporaryRoot, 'peitho-launch-')));
  assert.equal(path.dirname(workspace), temporaryRoot);
  assert.ok(path.basename(workspace).startsWith('peitho-launch-'));
  const database = path.join(workspace, 'archive.sqlite3');
  const sidecar = await startSidecar({ command: python, database, cwd: root });
  try {
    const identity = await (await sidecar.request('/v1/system/identity')).json();
    assert.equal(identity.api_version, 1);
    assert.equal(identity.archive_ready, true);
    const rival = startSidecar({ command: python, database, cwd: root });
    await assert.rejects(rival, /already open for writing/);
    const imported = await sidecar.request('/v1/imports', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ manifest: path.join(root, 'examples/demo-creator.json') }),
    });
    assert.equal(imported.status, 202);
    let job = await imported.json();
    const limit = Date.now() + 10_000;
    while (job.status !== 'completed' && Date.now() < limit) {
      await delay(40);
      job = await (await sidecar.request(`/v1/jobs/${job.id}`)).json();
    }
    assert.equal(job.status, 'completed');
    const evidence = await (await sidecar.request('/v1/search?q=Valeora')).json();
    assert.equal(evidence.length, 2);
    assert.ok(evidence.some((item) => item.start_ms === 12_400 && item.evidence_id));
    let status;
    while (Date.now() < limit) {
      status = await (await sidecar.request('/v1/retrieval/status')).json();
      if (status.tags_pending === 0) break;
      await delay(40);
    }
    assert.equal(status?.tags_pending, 0);
    const tagged = await (await sidecar.request('/v1/search?tag=topic:sponsorship-disclosure')).json();
    assert.equal(tagged.length, 1);
    const tags = await (await sidecar.request(`/v1/posts/${tagged[0].post_id}/tags`)).json();
    assert.ok(tags.tags.some((item) => item.evidence.some((source) => source.quote === 'Paid partnership')));
    const jsonPost = (pathname, body) => sidecar.request(pathname, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    const answer = await (await jsonPost('/v1/creators/demo_studio/ask', {
      question: 'Has she talked about Valeora?',
    })).json();
    assert.equal(answer.status, 'supported');
    assert.ok(answer.citations.some((source) => source.start_ms === 12_400));
    const profile = await (await jsonPost('/v1/brand-profiles', {
      brand: { name: 'Peitho Labs' }, category: 'Skincare', competitors: [{ name: 'Valeora' }],
    })).json();
    let progress;
    const reviewLimit = Date.now() + 10_000;
    while (Date.now() < reviewLimit) {
      progress = await (await sidecar.request(`/v1/brand-profiles/${profile.id}`)).json();
      if (progress.posts_pending === 0) break;
      await delay(40);
    }
    assert.equal(progress?.posts_pending, 0);
    const findings = await (await sidecar.request(`/v1/findings?profile_id=${profile.id}&tier=disclosed`)).json();
    assert.equal(findings.items.length, 1);
    const finding = findings.items[0];
    const approved = await (await jsonPost(`/v1/findings/${finding.id}/reviews`, {
      action: 'approve', version: finding.version,
    })).json();
    assert.equal(approved.status, 'approved');
  } finally {
    await sidecar.stop();
    const exit = await sidecar.exited;
    await rm(workspace, { recursive: true, force: true });
    assert.equal(exit.code, 0);
  }
});
