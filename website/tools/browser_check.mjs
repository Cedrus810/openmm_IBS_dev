// Local Firefox WebDriver BiDi QA. Requires Node with WebSocket and Firefox on PATH.
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, readFile, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const site = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const base = process.argv[2] || 'http://127.0.0.1:8765/';
if (!/^http:\/\/(127\.0\.0\.1|localhost):\d+\//.test(base)) {
  throw new Error('Use a local loopback preview URL.');
}
const profile = await mkdtemp(join(tmpdir(), 'aibs-firefox-'));
await writeFile(join(profile, 'user.js'), [
  'user_pref("browser.shell.checkDefaultBrowser", false);',
  'user_pref("browser.startup.homepage_override.mstone", "ignore");',
  'user_pref("browser.newtabpage.enabled", false);',
  'user_pref("app.update.auto", false);',
  'user_pref("datareporting.healthreport.uploadEnabled", false);',
  'user_pref("toolkit.telemetry.enabled", false);',
].join('\n'));
const firefox = spawn('firefox', ['--headless', '--no-remote', '--profile', profile,
  '--remote-debugging-port', '9235', 'about:blank'], { stdio: ['ignore', 'pipe', 'pipe'] });
let browserLog = '';
firefox.stdout.on('data', d => { browserLog += d; });
firefox.stderr.on('data', d => { browserLog += d; });
const pause = ms => new Promise(r => setTimeout(r, ms));
let socket;
let nextId = 1;
const pending = new Map();
const report = { date: '2026-11-01', base, browser: 'Firefox', checks: [], errors: [] };

async function connect() {
  for (let attempt = 0; attempt < 60; attempt++) {
    if (firefox.exitCode !== null) throw new Error(`Firefox exited: ${browserLog}`);
    try {
      socket = await new Promise((accept, reject) => {
        const ws = new WebSocket('ws://127.0.0.1:9235/session');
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
}
function command(method, params = {}) {
  return new Promise((accept, reject) => {
    const id = nextId++;
    const timer = setTimeout(() => { pending.delete(id); reject(new Error(`Timed out: ${method}`)); }, 20000);
    pending.set(id, { resolve: accept, reject, timer });
    socket.send(JSON.stringify({ id, method, params }));
  });
}
let context;
async function evaluate(expression) {
  const result = await command('script.evaluate', { expression, target: { context }, awaitPromise: true });
  if (result.type !== 'success') throw new Error(JSON.stringify(result));
  return result.result.value;
}
async function inspect() {
  return JSON.parse(await evaluate(`JSON.stringify({
    title: document.title,
    width: innerWidth,
    scrollWidth: document.documentElement.scrollWidth,
    h1: document.querySelectorAll('h1').length,
    brokenImages: [...document.images].filter(i=>!i.complete || !i.naturalWidth).map(i=>i.src),
    tables: document.querySelectorAll('main table').length,
    scrollableTables: document.querySelectorAll('main .table-responsive').length,
    equations: document.querySelectorAll('math').length,
    overflowingElements: [...document.querySelectorAll('main *')].filter(e=>e.getBoundingClientRect().right>innerWidth+1 && getComputedStyle(e).position!=='absolute').slice(0,12).map(e=>({tag:e.tagName,cls:e.className?.baseVal??e.className,right:Math.round(e.getBoundingClientRect().right)})),
    navigation: [...document.querySelectorAll('.navbar a.nav-link')].map(a=>a.textContent.trim())
  })`));
}
async function screenshot(name) {
  const { data } = await command('browsingContext.captureScreenshot', { context, origin: 'viewport', format: { type: 'image/png' } });
  await writeFile(join(site, 'reports/screenshots', name), Buffer.from(data, 'base64'));
}

try {
  await connect();
  const session = await command('session.new', { capabilities: {} });
  report.browserVersion = session.capabilities.browserVersion;
  ({ context } = await command('browsingContext.create', { type: 'tab' }));
  await mkdir(join(site, 'reports/screenshots'), { recursive: true });
  const pages = ['index', 'method', 'results', 'getting-started', 'reference', 'api', 'reproducibility'];
  for (const width of [1440, 390]) {
    await command('browsingContext.setViewport', { context, viewport: { width, height: 1050 }, devicePixelRatio: 1 });
    for (const page of pages) {
      await command('browsingContext.navigate', { context, url: `${base}${page}.html`, wait: 'complete' });
      await pause(350);
      const check = { page, ...await inspect() };
      report.checks.push(check);
      if (check.scrollWidth > width + 1) report.errors.push(`${page} at ${width}: page overflows to ${check.scrollWidth}`);
      if (check.h1 !== 1 || check.brokenImages.length) report.errors.push(`${page} at ${width}: heading/image failure`);
      if (check.tables !== check.scrollableTables) report.errors.push(`${page} at ${width}: uncontained table`);
      await screenshot(`${page}-${width}.png`);
    }
  }
  await command('browsingContext.navigate', { context, url: `${base}method.html`, wait: 'complete' });
  await evaluate(`document.querySelector('.equation-scroll').scrollIntoView({block:'center',behavior:'instant'}); true`);
  await pause(200);
  report.focusViews = [{name:'method-equation-390',scrollY:await evaluate('scrollY')}];
  report.equationContainers = JSON.parse(await evaluate(`JSON.stringify([...document.querySelectorAll('.equation-scroll')].map(e=>({width:e.clientWidth,scrollWidth:e.scrollWidth})))`));
  await screenshot('method-equation-390.png');
  await command('browsingContext.navigate', { context, url: `${base}results.html`, wait: 'complete' });
  await evaluate(`document.querySelector('.table-responsive').scrollIntoView({block:'center',behavior:'instant'}); true`);
  await pause(200);
  report.focusViews.push({name:'results-table-390',scrollY:await evaluate('scrollY')});
  await screenshot('results-table-390.png');
  await command('browsingContext.navigate', { context, url: `${base}index.html`, wait: 'complete' });
  await evaluate(`document.querySelector('.navbar-toggler').click(); true`);
  await pause(350);
  report.mobileMenu = await evaluate(`document.querySelector('.navbar-toggler').getAttribute('aria-expanded')`);
  if (report.mobileMenu !== 'true') report.errors.push('Mobile navigation did not open.');
  await command('browsingContext.setViewport', { context, viewport: { width: 1440, height: 1050 }, devicePixelRatio: 1 });
  await command('browsingContext.navigate', { context, url: `${base}index.html`, wait: 'complete' });
  await evaluate(`window.scrollTo({top:0,behavior:'instant'}); true`);
  await evaluate(`document.querySelector('#quarto-search button').click(); true`);
  await pause(300);
  report.search = [];
  for (const term of ['generator', 'deletion', 'resume']) {
    await evaluate(`(() => { const i=document.querySelector('.aa-Input'); i.value=${JSON.stringify(term)}; i.dispatchEvent(new Event('input',{bubbles:true})); return true; })()`);
    await pause(650);
    const matches = JSON.parse(await evaluate(`JSON.stringify([...document.querySelectorAll('.aa-Item a')].map(a=>({text:a.textContent.trim(),href:a.getAttribute('href')})))`));
    report.search.push({ term, matches });
    if (!matches.length) report.errors.push(`No browser search results for ${term}.`);
  }
  await screenshot('search-desktop.png');
  await evaluate(`document.querySelector('.aa-Item a').click(); true`);
  await pause(650);
  report.searchNavigation = JSON.parse(await evaluate(`JSON.stringify({url:location.href,anchorFound:!location.hash || !!document.getElementById(decodeURIComponent(location.hash.slice(1)))})`));
  if (!report.searchNavigation.url.includes('getting-started.html') || !report.searchNavigation.anchorFound) report.errors.push('Resume search result did not navigate to a valid usage-guide target.');
  report.status = report.errors.length ? 'FAIL' : 'PASS';
} catch (error) {
  report.status = 'FAIL';
  report.errors.push(String(error));
} finally {
  if (socket?.readyState === WebSocket.OPEN) {
    try { await command('session.end'); } catch {}
    socket.close();
  }
  firefox.kill('SIGTERM');
  await writeFile(join(site, 'reports/browser-check.json'), JSON.stringify(report, null, 2) + '\n');
  await writeFile(join(site, 'reports/browser.log'), browserLog);
  await pause(500);
  await rm(profile, { recursive: true, force: true }).catch(() => {});
}
console.log(JSON.stringify(report, null, 2));
if (report.status !== 'PASS') process.exitCode = 1;
