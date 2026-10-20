const { spawn } = require('node:child_process');
const { randomBytes, randomUUID } = require('node:crypto');
const { resolve } = require('node:path');
const { createInterface } = require('node:readline');

const API_VERSION = 1;

function deadline(ms, value) {
  return new Promise((settle) => setTimeout(settle, ms, value).unref());
}

// Electron main can supply the packaged Python executable and resource cwd.
async function startSidecar({ command, database, cwd, startupMs = 30_000, shutdownMs = 10_000, env = {} }) {
  const token = randomBytes(32).toString('base64url');
  const launchId = randomUUID();
  const child = spawn(command, ['-m', 'peitho', '--db', resolve(database), 'serve', '--parent-pipe'], {
    cwd,
    env: { ...process.env, ...env, PEITHO_API_TOKEN: token, PEITHO_LAUNCH_ID: launchId, PYTHONNOUSERSITE: '1' },
    stdio: ['pipe', 'pipe', 'pipe'],
    windowsHide: true,
  });
  let diagnostic = '';
  child.stderr.setEncoding('utf8');
  child.stderr.on('data', (chunk) => { diagnostic = (diagnostic + chunk).slice(-3000); });
  child.stdin.on('error', () => {});

  const exited = new Promise((settle) => {
    child.once('close', (code, signal) => settle({ code, signal }));
    child.once('error', (error) => settle({ error }));
  });
  const lines = createInterface({ input: child.stdout });
  let backendPid;
  const ready = new Promise((settle) => {
    lines.on('line', (line) => {
      let value;
      try { value = JSON.parse(line); } catch { return; }
      if (value?.event === 'ready') settle(value);
    });
  });

  async function stop() {
    if (!child.stdin.destroyed) child.stdin.end('shutdown\n');
    if (!(await Promise.race([exited, deadline(shutdownMs, null)]))) {
      if (backendPid && backendPid !== child.pid) {
        try { process.kill(backendPid, 'SIGKILL'); } catch (error) {
          if (error.code !== 'ESRCH') throw error;
        }
      }
      child.kill();
      await exited;
    }
  }

  try {
    const info = await Promise.race([ready, exited, deadline(startupMs, null)]);
    if (info?.service !== 'peitho' || info.api_version !== API_VERSION || info.launch_id !== launchId
        || !Number.isInteger(info.port) || info.port < 1 || info.port > 65535
        || !Number.isInteger(info.pid) || info.pid < 1) {
      const note = diagnostic.trim() || info?.error?.message || 'Sidecar failed to report a valid startup identity.';
      throw new Error(note);
    }
    const origin = `http://127.0.0.1:${info.port}`;
    async function request(path, options = {}) {
      if (path !== '/health' && !path.startsWith('/v1/')) throw new Error('Invalid sidecar route.');
      const headers = new Headers(options.headers);
      headers.set('Authorization', `Bearer ${token}`);
      // Cold semantic queries on a large archive take longer than ordinary reads.
      const slow = /^\/v1\/creators\/[^/?]+\/ask(?:\?|$)/.test(path)
        || /^\/v1\/search\?(?:.*&)?mode=(?:semantic|hybrid)(?:&|$)/.test(path);
      const timeout = slow ? 30_000 : 5_000;
      return fetch(origin + path, { ...options, headers, redirect: 'error',
        signal: options.signal ?? AbortSignal.timeout(timeout) });
    }
    const response = await request('/v1/system/identity');
    const identity = response.ok ? await response.json() : null;
    if (identity?.service !== 'peitho' || identity.api_version !== API_VERSION
        || identity.launch_id !== launchId || identity.pid !== info.pid || !identity.archive_ready) {
      throw new Error('Sidecar readiness verification failed.');
    }
    backendPid = identity.pid;
    return { request, stop, exited };
  } catch (error) {
    await stop();
    throw error;
  }
}

module.exports = { startSidecar };
