// Full-page screenshots via Firefox WebDriver BiDi (loopback preview only).
// Variant of browser_check.mjs: capture origin 'document' for design review.
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const site = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const base = process.argv[2] || 'http://127.0.0.1:8765/';
if (!/^http:\/\/(127\.0\.0\.1|localhost):\d+\//.test(base)) {
  throw new Error('Use a local loopback preview URL.');
}
const profile = await mkdtemp(join(tmpdir(), 'aibs-firefox-full-'));
await writeFile(join(profile, 'user.js'),
  'user_pref("browser.startup.homepage_override.mstone", "ignore");\n');
const firefox = spawn('firefox', ['--headless', '--no-remote', '--profile', profile,
  '--remote-debugging-port', '9236', 'about:blank'], { stdio: ['ignore', 'pipe', 'pipe'] });
let browserLog = '';
firefox.stdout.on('data', d => { browserLog += d; });
firefox.stderr.on('data', d => { browserLog += d; });
const pause = ms => new Promise(r => setTimeout(r, ms));
let socket, nextId = 1;
const pending = new Map();

for (let attempt = 0; attempt < 60; attempt++) {
  if (firefox.exitCode !== null) throw new Error(`Firefox exited: ${browserLog}`);
  try {
    socket = await new Promise((accept, reject) => {
      const ws = new WebSocket('ws://127.0.0.1:9236/session');
      ws.addEventListener('open', () => accept(ws), { once: true });
      ws.addEventListener('error', reject, { once: true });
    });
    break;
  } catch { await pause(250); }
}
if (!socket) throw new Error(`No BiDi connection: ${browserLog}`);
socket.addEventListener('message', ({ data }) => {
  const item = JSON.parse(data);
  const waiter = pending.get(item.id);
  if (!waiter) return;
  clearTimeout(waiter.timer);
  pending.delete(item.id);
  if (item.type === 'error') waiter.reject(new Error(JSON.stringify(item)));
  else waiter.resolve(item.result);
});
function command(method, params = {}) {
  return new Promise((accept, reject) => {
    const id = nextId++;
    const timer = setTimeout(() => { pending.delete(id); reject(new Error(`Timed out: ${method}`)); }, 30000);
    pending.set(id, { resolve: accept, reject, timer });
    socket.send(JSON.stringify({ id, method, params }));
  });
}

try {
  await command('session.new', { capabilities: {} });
  const { context } = await command('browsingContext.create', { type: 'tab' });
  const out = join(site, 'reports/screenshots/fullpage');
  await mkdir(out, { recursive: true });
  const pages = ['index', 'method', 'results', 'getting-started', 'reference', 'api', 'reproducibility'];
  const summary = [];
  for (const width of [1440, 390]) {
    await command('browsingContext.setViewport', { context, viewport: { width, height: 1000 }, devicePixelRatio: 1 });
    for (const page of pages) {
      await command('browsingContext.navigate', { context, url: `${base}${page}.html`, wait: 'complete' });
      await pause(400);
      const { data } = await command('browsingContext.captureScreenshot',
        { context, origin: 'document', format: { type: 'image/png' } });
      const name = `${page}-${width}-full.png`;
      await writeFile(join(out, name), Buffer.from(data, 'base64'));
      const height = await command('script.evaluate', {
        expression: 'document.documentElement.scrollHeight',
        target: { context }, awaitPromise: true,
      }).then(r => r.result.value);
      summary.push({ name, width, height });
      console.log(`${name}  (${width}x${height})`);
    }
  }
} finally {
  if (socket?.readyState === WebSocket.OPEN) {
    try { await command('session.end'); } catch {}
    socket.close();
  }
  firefox.kill('SIGTERM');
  await pause(400);
  await rm(profile, { recursive: true, force: true }).catch(() => {});
}
console.log('done');
