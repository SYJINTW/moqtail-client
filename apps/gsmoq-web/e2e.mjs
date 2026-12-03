// End-to-end run of the GS-MoQ web client on one machine: relay + publisher (target/release) + headless Chromium.
//   node e2e.mjs --data <dataset dir> [--trace <camera path json>] [--seconds 30] [--port 4790] [--rank all] [--box extent] [--model NAME] [--buffer-mb MB] [--size 1920x1080] --out <dir>
//   --buffer-mb: limit on what the page holds, MB of decoded Gaussians (the page's buffer_mb=; ours' eviction per MoQ object); the page's
//   own default is 250, 0 = it holds everything.
//   --record-dir: where the camera paths of viewers who open the page with record= are kept (default <out>/view_traces).
//   --serve: no headless browser; prints the URL to open in your own browser and runs until Ctrl-C.
//   --inspect <port>: the page in headless Chromium on this machine's GPU, kept open until Ctrl-C, with Chrome's remote debugging on
//   that TCP port (localhost only): from a machine without a GPU, forward the port (ssh -L <port>:localhost:<port> <this machine>),
//   open chrome://inspect in Chrome, add localhost:<port> under Configure, and inspect the page: its view is shown and takes the mouse.
//   --host <name>: the name browsers reach the relay by (certificate and URL; default localhost); the relay then listens
//   on every address and a remote browser needs UDP <port> open. The page itself is always opened as http://localhost:...
//   (WebTransport needs a secure context, which plain http is only on localhost): from another machine, forward its
//   port first (ssh -L 5190:localhost:5190 <this machine>).
// Writes <out>/stats.csv (once a second: Gaussians, objects, bytes, failed SUBSCRIBEs), <out>/last.png, <out>/run.mp4
// (every frame the page drew, as JPEG 95 from Chromium's screencast, then H.264 CRF 18: Playwright's own recorder caps
// the bitrate at 1.44 Mbit/s for 960x540 and smears moving foliage), relay.log, publisher.log, console.log. The relay gets a fresh self-signed ECDSA certificate (valid 10 days: WebTransport's
// serverCertificateHashes accepts at most 14), so no CA is involved.
import { spawn, execFileSync } from 'node:child_process'
import { createHash, X509Certificate } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync, appendFileSync, openSync, existsSync, rmSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { parseArgs } from 'node:util'
import { createServer } from 'vite'
import { chromium } from 'playwright'

const { values: a } = parseArgs({
  options: {
    data: { type: 'string' }, trace: { type: 'string' }, out: { type: 'string' },
    seconds: { type: 'string', default: '30' }, port: { type: 'string', default: '4790' }, rank: { type: 'string', default: '' }, box: { type: 'string', default: '' }, model: { type: 'string' }, 'buffer-mb': { type: 'string', default: '' }, 'record-dir': { type: 'string' },
    serve: { type: 'boolean', default: false }, inspect: { type: 'string' }, host: { type: 'string', default: 'localhost' }, size: { type: 'string', default: '1920x1080' },
  },
})
const here = resolve(import.meta.dirname), repo = resolve(here, '../..'), out = resolve(a.out)
mkdirSync(out, { recursive: true })

const key = join(out, 'key.pem'), cert = join(out, 'cert.pem')
execFileSync('openssl', ['req', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:prime256v1', '-nodes', '-days', '10',
  '-subj', `/CN=${a.host}`, '-addext', `subjectAltName=DNS:localhost,IP:127.0.0.1${a.host === 'localhost' ? '' : `,DNS:${a.host}`}`, '-keyout', key, '-out', cert], { stdio: 'ignore' })
const hash = createHash('sha256').update(new X509Certificate(readFileSync(cert)).raw).digest('base64')

const procs = []
const start = (name, cmd, args, env = {}) => {
  const log = openSync(join(out, `${name}.log`), 'w')
  const p = spawn(cmd, args, { cwd: repo, env: { ...process.env, RUST_LOG: process.env.RUST_LOG ?? 'warn', ...env }, stdio: ['ignore', log, log] })
  procs.push(p)
  return p
}
const stop = () => procs.forEach((p) => p.exitCode === null && p.kill('SIGTERM'))
process.on('exit', stop)
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

const remote = a.host !== 'localhost'
start('relay', join(repo, 'target/release/relay'), ['--port', a.port, '--cert-file', cert, '--key-file', key, ...(remote ? ['--host', '::'] : [])])
await sleep(1000)
// the server PUBLISHes every track and the page opens once the relay holds the scene (READY), as edge/run_round.py starts every run
rmSync(join(out, 'publisher'), { recursive: true, force: true })
start('publisher', join(repo, 'target/release/origin-edge'),
  ['-c', 'publish-namespace', '--namespace', 'mymoqtail', '--server', `moqt://127.0.0.1:${a.port}`, '--no-cert-validation', '--send-policy', 'base_first', '--publish-tracks', '--log-dir', join(out, 'publisher')],
  { MOQ_DATASET_DIR: resolve(a.data) })
while (!existsSync(join(out, 'publisher', 'READY'))) await sleep(200)

process.env.GSMOQ_DATA = resolve(a.data)
process.env.GSMOQ_RECORD_DIR = resolve(a['record-dir'] ?? join(out, 'view_traces'))
process.env.GSMOQ_RELAY = JSON.stringify({ relay: `https://${a.host}:${a.port}/`, hash })
if (a.trace) process.env.GSMOQ_TRACE = resolve(a.trace)
const vite = await createServer({ root: here, configFile: join(here, 'vite.config.ts'), server: { port: 5190 + (Number(a.port) % 10), host: 'localhost' }, logLevel: 'error' })
await vite.listen()
const q = new URLSearchParams({ relay: `https://${a.host}:${a.port}/`, hash, data: '/data/', ...(a.trace ? { trace: '/trace.json' } : {}), ...(a.rank ? { rank: a.rank } : {}), ...(a.box ? { box: a.box } : {}), ...(a.model !== undefined ? { model: a.model } : {}), ...(a['buffer-mb'] ? { buffer_mb: a['buffer-mb'] } : {}) })
const url = `http://localhost:${vite.config.server.port}/?${q}`
if (a.serve) {
  console.log(`open ${url}\n(Ctrl-C stops relay, publisher and page server; logs in ${out})`)
  process.on('SIGINT', () => process.exit(0))
  await new Promise(() => {})
}
// WebGL on the machine's GPU (ANGLE over EGL); headless Chromium's default is the CPU renderer, 30 s and more per frame at 6 M Gaussians
const browser = await chromium.launch({ args: ['--use-angle=gl-egl', '--ignore-gpu-blocklist', ...(a.inspect ? [`--remote-debugging-port=${a.inspect}`] : [])] })
const [width, height] = a.size.split('x').map(Number)
const ctx = await browser.newContext({ viewport: { width, height } })
const page = await ctx.newPage()
if (a.inspect) {
  await page.goto(url)
  console.log(`page open in Chromium on this machine; chrome://inspect on localhost:${a.inspect} shows it (logs in ${out})`)
  process.on('SIGINT', () => process.exit(0))
  await new Promise(() => {})
}
const framesDir = join(out, 'frames'), frameTimes = []
mkdirSync(framesDir, { recursive: true })
const cdp = await ctx.newCDPSession(page)
cdp.on('Page.screencastFrame', (f) => {
  writeFileSync(join(framesDir, `${String(frameTimes.length).padStart(6, '0')}.jpg`), Buffer.from(f.data, 'base64'))
  frameTimes.push(f.metadata.timestamp)
  cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {})
})
await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 95, maxWidth: width, maxHeight: height })
const consoleLog = []
page.on('console', (m) => consoleLog.push(`${m.type()} ${m.text()}`))
page.on('pageerror', (e) => consoleLog.push(`pageerror ${e.message}`))
await page.goto(url)

const rows = ['t_s,stage,gaussians,objects,bytes,failed,evicted']
writeFileSync(join(out, 'stats.csv'), rows[0] + '\n')
for (let s = 1; s <= Number(a.seconds); s++) {
  await sleep(1000)
  // a page whose main thread is busy answers late: a missing answer is an empty row, not a stalled run
  const st = await Promise.race([page.evaluate(() => window.GSMOQ ?? null), sleep(2000).then(() => null)])
  rows.push(st ? `${s},${st.stage},${st.gaussians},${st.objects},${st.bytes},${st.failed},${st.evicted}` : `${s},,,,,,`)
  appendFileSync(join(out, 'stats.csv'), rows.at(-1) + '\n')
}
await page.screenshot({ path: join(out, 'last.png') })
await cdp.send('Page.stopScreencast')
await ctx.close()
// each frame shown until the next one arrived: the video runs at the page's own pace, resampled to 30 fps
const list = frameTimes.map((t, i) => `file '${String(i).padStart(6, '0')}.jpg'\nduration ${((frameTimes[i + 1] ?? t + 1 / 30) - t).toFixed(4)}`)
writeFileSync(join(framesDir, 'list.txt'), list.join('\n') + '\n')
execFileSync('ffmpeg', ['-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', join(framesDir, 'list.txt'), '-vf', 'fps=30',
  '-c:v', 'libx264', '-crf', '18', '-preset', 'slow', '-pix_fmt', 'yuv420p', join(out, 'run.mp4')])
await browser.close()
await vite.close()
writeFileSync(join(out, 'console.log'), consoleLog.join('\n') + '\n')
stop()
console.log(rows.at(-1), `| failed console lines: ${consoleLog.filter((l) => /error|warn/i.test(l)).length}`)
process.exit(0)
