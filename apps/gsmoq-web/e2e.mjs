// End-to-end run of the GS-MoQ web client on one machine: relay + publisher (target/release) + headless Chromium.
//   node e2e.mjs --data <dataset dir> [--trace <camera path json>[,<json>...]] [--seconds 30] [--port 4790] [--rank all] [--box extent] [--model NAME] [--buffer-mb MB] [--requests N] [--size 1920x1080] [--viewers N] [--gpu I] [--no-video] --out <dir>
//   --viewers: that many pages at once in the one headless browser, viewer k on the k-th camera path of --trace (round and round).
//   --gpu: the nvidia-smi index of the GPU headless Chromium draws on (EGL's first device; on mario 3), whose used memory goes into stats.csv.
//   --no-video: no screencast and no run.mp4 (the screencast costs the page frames: leave it out when frames per second are measured).
//   --buffer-mb: limit on what the page holds, MB of decoded Gaussians (the page's buffer_mb=; ours' eviction per MoQ object); the page's
//   own default is 250, 0 = it holds everything.
//   --requests: the most requests a page keeps open at once (the page's requests=, default 90). --request fetch | subscribe: how the page
//   asks for a tile (its request=). --batch tile | tu: one renderer batch per tile or per MoQ object (its group=).
//   --send-log: the relay's send log (bytes sent per stream) into <out>/send_log.csv.
//   --netlog: Chromium's network log into <out>/netlog.json (every QUIC packet and frame: about a GB per 20 s at full rate).
//   --record-dir: where the camera paths of viewers who open the page with record= are kept (default <out>/view_traces).
//   --serve: no headless browser; prints the URL to open in your own browser and runs until Ctrl-C.
//   --inspect <port>: the page in headless Chromium on this machine's GPU, kept open until Ctrl-C, with Chrome's remote debugging on
//   that TCP port (localhost only): from a machine without a GPU, forward the port (ssh -L <port>:localhost:<port> <this machine>),
//   open chrome://inspect in Chrome, add localhost:<port> under Configure, and inspect the page: its view is shown and takes the mouse.
//   --host <name>: the name browsers reach the relay by (certificate and URL; default localhost); the relay then listens
//   on every address and a remote browser needs UDP <port> open. The page itself is always opened as http://localhost:...
//   (WebTransport needs a secure context, which plain http is only on localhost): from another machine, forward its
//   port first (ssh -L 5190:localhost:5190 <this machine>).
// Writes <out>/stats.csv (once a second, a row per viewer: the page's counters since its start (Gaussians held, objects received and refused
// by its buffer, bytes, failed SUBSCRIBEs, evicted objects, frames drawn, ms its main thread was held), the GPU's used memory, the resident
// (SUBSCRIBEs sent and answered come before the objects) memory of all browser processes, of the relay and of the server and their CPU seconds), <out>/last.png, <out>/run.mp4 (viewer 1;
// every frame the page drew, as JPEG 95 from Chromium's screencast, then H.264 CRF 18: Playwright's own recorder caps
// the bitrate at 1.44 Mbit/s for 960x540 and smears moving foliage), relay.log, publisher.log, console.log (viewer, kind, text). The relay gets a fresh self-signed ECDSA certificate (valid 10 days: WebTransport's
// serverCertificateHashes accepts at most 14), so no CA is involved.
import { spawn, execFile, execFileSync } from 'node:child_process'
import { createHash, X509Certificate } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync, appendFileSync, openSync, existsSync, rmSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { parseArgs, promisify } from 'node:util'
import { createServer } from 'vite'
import { chromium } from 'playwright'

const { values: a } = parseArgs({
  options: {
    data: { type: 'string' }, trace: { type: 'string' }, out: { type: 'string' },
    seconds: { type: 'string', default: '30' }, port: { type: 'string', default: '4790' }, rank: { type: 'string', default: '' }, box: { type: 'string', default: '' }, model: { type: 'string' }, 'buffer-mb': { type: 'string', default: '' }, requests: { type: 'string', default: '' }, request: { type: 'string', default: '' }, batch: { type: 'string', default: '' }, unread: { type: 'string', default: '' }, 'record-dir': { type: 'string' },
    serve: { type: 'boolean', default: false }, inspect: { type: 'string' }, host: { type: 'string', default: 'localhost' }, size: { type: 'string', default: '1920x1080' },
    viewers: { type: 'string', default: '1' }, gpu: { type: 'string' }, 'no-video': { type: 'boolean', default: false }, netlog: { type: 'boolean', default: false }, 'send-log': { type: 'boolean', default: false },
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
// the relay and the server gone, so the next run can take the port
const stopped = () => Promise.all(procs.map((p) => p.exitCode !== null || new Promise((r) => p.once('exit', r))))
process.on('exit', stop)
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

const remote = a.host !== 'localhost'
start('relay', join(repo, 'target/release/relay'), ['--port', a.port, '--cert-file', cert, '--key-file', key, '--conn-log', join(out, 'conn_log.csv'), ...(a['send-log'] ? ['--send-log', join(out, 'send_log.csv')] : []), ...(remote ? ['--host', '::'] : [])])
await sleep(1000)
// the server PUBLISHes every track and the page opens once the relay holds the scene (READY), as edge/run_round.py starts every run
rmSync(join(out, 'publisher'), { recursive: true, force: true })
start('publisher', join(repo, 'target/release/origin-edge'),
  ['-c', 'publish-namespace', '--namespace', 'mymoqtail', '--server', `moqt://127.0.0.1:${a.port}`, '--no-cert-validation', '--send-policy', 'base_first', '--publish-tracks', '--log-dir', join(out, 'publisher')],
  { MOQ_DATASET_DIR: resolve(a.data) })
while (!existsSync(join(out, 'publisher', 'READY'))) {
  // a relay that could not start (its port still taken) or a refused server would leave this waiting for good
  if (procs.some((p) => p.exitCode !== null)) {
    console.error(`relay or server stopped before the scene was published: ${out}/relay.log, publisher.log`)
    process.exit(1)
  }
  await sleep(200)
}

process.env.GSMOQ_DATA = resolve(a.data)
process.env.GSMOQ_RECORD_DIR = resolve(a['record-dir'] ?? join(out, 'view_traces'))
process.env.GSMOQ_RELAY = JSON.stringify({ relay: `https://${a.host}:${a.port}/`, hash })
if (a.trace) process.env.GSMOQ_TRACE = a.trace.split(',').map((t) => resolve(t)).join(',')
const vite = await createServer({ root: here, configFile: join(here, 'vite.config.ts'), server: { port: 5190 + (Number(a.port) % 10), host: 'localhost' }, logLevel: 'error' })
await vite.listen()
const pageUrl = (viewer) => `http://localhost:${vite.config.server.port}/?` + new URLSearchParams({ relay: `https://${a.host}:${a.port}/`, hash, data: '/data/', ...(a.trace ? { trace: `/trace${viewer || ''}.json` } : {}), ...(a.rank ? { rank: a.rank } : {}), ...(a.box ? { box: a.box } : {}), ...(a.model !== undefined ? { model: a.model } : {}), ...(a['buffer-mb'] ? { buffer_mb: a['buffer-mb'] } : {}), ...(a.requests ? { requests: a.requests } : {}), ...(a.request ? { request: a.request } : {}), ...(a.batch ? { batch: a.batch } : {}), ...(a.unread ? { unread: a.unread } : {}) })
const url = pageUrl(0)
if (a.serve) {
  console.log(`open ${url}\n(Ctrl-C stops relay, publisher and page server; logs in ${out})`)
  process.on('SIGINT', () => process.exit(0))
  await new Promise(() => {})
}
// WebGL on the machine's GPU (ANGLE over EGL); headless Chromium's default is the CPU renderer, 30 s and more per frame at 6 M Gaussians
const browser = await chromium.launch({ args: ['--use-angle=gl-egl', '--ignore-gpu-blocklist', ...(a.inspect ? [`--remote-debugging-port=${a.inspect}`] : []), ...(a.netlog ? [`--log-net-log=${join(out, 'netlog.json')}`] : [])] })
const [width, height] = a.size.split('x').map(Number)
const ctx = await browser.newContext({ viewport: { width, height } })
const page = await ctx.newPage()
if (a.inspect) {
  await page.goto(url)
  console.log(`page open in Chromium on this machine; chrome://inspect on localhost:${a.inspect} shows it (logs in ${out})`)
  process.on('SIGINT', () => process.exit(0))
  await new Promise(() => {})
}
const consoleLog = []
const pages = [page]
for (let v = 1; v < Number(a.viewers); v++) pages.push(await (await browser.newContext({ viewport: { width, height } })).newPage())
pages.forEach((pg, v) => {
  pg.on('console', (m) => consoleLog.push(`${v + 1} ${m.type()} ${m.text()}`))
  pg.on('pageerror', (e) => consoleLog.push(`${v + 1} pageerror ${e.message}`))
  pg.on('crash', () => consoleLog.push(`${v + 1} crash the page's process died`))
})
const framesDir = join(out, 'frames'), frameTimes = []
const cdp = await ctx.newCDPSession(page)
if (!a['no-video']) {
  mkdirSync(framesDir, { recursive: true })
  cdp.on('Page.screencastFrame', (f) => {
    writeFileSync(join(framesDir, `${String(frameTimes.length).padStart(6, '0')}.jpg`), Buffer.from(f.data, 'base64'))
    frameTimes.push(f.metadata.timestamp)
    cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {})
  })
  await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 95, maxWidth: width, maxHeight: height })
}
await Promise.all(pages.map((pg, v) => pg.goto(pageUrl(v))))

const run = promisify(execFile)
// resident MB and CPU seconds of a process we started (/proc/<pid>/stat: utime, stime in 1/100 s, rss in 4 KiB pages)
const proc = (p) => {
  try {
    const f = readFileSync(`/proc/${p.pid}/stat`, 'utf8').split(') ')[1].split(' ')
    return `${((Number(f[21]) * 4096) / 1e6).toFixed(0)},${((Number(f[11]) + Number(f[12])) / 100).toFixed(2)}`
  } catch {
    return ','
  }
}
// resident MB of every browser process: the processes under this one that are neither the relay nor the server
const browserMb = async () => {
  const rows = (await run('ps', ['-eo', 'pid=,ppid=,rss='])).stdout.trim().split('\n').map((l) => l.trim().split(/\s+/).map(Number))
  const ours = new Set([process.pid])
  for (let grew = true; grew; ) {
    grew = false
    for (const [pid, ppid] of rows) if (ours.has(ppid) && !ours.has(pid) && !procs.some((p) => p.pid === pid)) grew = ours.add(pid) && true
  }
  return (rows.filter(([pid]) => ours.has(pid) && pid !== process.pid).reduce((sum, r) => sum + r[2], 0) / 1e3).toFixed(0)
}
const gpuMb = async () => (a.gpu ? (await run('nvidia-smi', ['--query-gpu=memory.used', '--format=csv,noheader,nounits', '-i', a.gpu])).stdout.trim() : '')
// a page whose main thread is busy answers late: a missing answer is a row without the page's counters, not a stalled run
const counters = (pg) => Promise.race([pg.evaluate(() => (window.GSMOQ ? { ...window.GSMOQ, now: performance.now() } : null)).catch(() => null), sleep(2000).then(() => null)])

// each viewer's logs of the Rust client (arrivals.csv, evictions.csv, buffer.csv, subscribes.csv, priorities.csv, tracks.csv) into
// <out>/viewer_<k>/ (k from 0, as the Rust viewers' folders; stats.csv counts viewers from 1), with its camera path in trace_path,
// so the scorers and checkers read a page as a Rust viewer
const traces = a.trace ? a.trace.split(',').map((t) => resolve(t)) : []
pages.forEach((_, v) => {
  mkdirSync(join(out, `viewer_${v}`), { recursive: true })
  if (traces.length) writeFileSync(join(out, `viewer_${v}`, 'trace_path'), traces[v % traces.length] + '\n')
})
const takeLogs = (pg, v) => Promise.race([pg.evaluate(() => window.GSMOQ_LOGS?.() ?? []).catch(() => []), sleep(2000).then(() => [])])
  .then((l) => { for (let k = 0; k < l.length; k += 2) appendFileSync(join(out, `viewer_${v}`, l[k]), l[k + 1]) })
const rows = ['t_s,viewer,stage,page_s,gaussians,asked,answered,stuck,objects,refused,bytes,failed,evicted,frames,longtask_ms,gpu_mb,browser_rss_mb,relay_rss_mb,relay_cpu_s,server_rss_mb,server_cpu_s,load_1min,meshes,textures,programs,js_heap_mb,streams_accepted,streams_ended,streams_reset,streams_failed,sent,streams_waiting,stream_mb_read,streams_stopped']
writeFileSync(join(out, 'stats.csv'), rows[0] + '\n')
const began = Date.now()
for (let s = 1; s <= Number(a.seconds); s++) {
  await sleep(Math.max(0, began + s * 1000 - Date.now()))
  const [sts, gpu, mb] = await Promise.all([Promise.all(pages.map(counters)), gpuMb().catch(() => ''), browserMb().catch(() => ''), Promise.all(pages.map(takeLogs))])
  const machine = `${gpu},${mb},${proc(procs[0])},${proc(procs[1])},${readFileSync('/proc/loadavg', 'utf8').split(' ')[0]}`
  sts.forEach((st, v) => {
    const mine = st ? `${st.stage},${((st.now - st.t0) / 1000).toFixed(2)},${st.gaussians},${st.asked},${st.answered},${st.stuck},${st.objects},${st.refused},${st.bytes},${st.failed},${st.evicted},${st.frames},${st.longtask_ms.toFixed(0)}` : ',,,,,,,,,,,,'
    rows.push(`${((Date.now() - began) / 1000).toFixed(1)},${v + 1},${mine},${machine},${st ? `${st.meshes},${st.textures},${st.programs},${st.js_heap_mb},${st.streams_accepted},${st.streams_ended},${st.streams_reset},${st.streams_failed},${st.sent},${st.streams_waiting},${st.stream_mb_read},${st.streams_stopped}` : ',,,,,,,,,,,'}`)
    appendFileSync(join(out, 'stats.csv'), rows.at(-1) + '\n')
  })
}
await Promise.all(pages.map(takeLogs)) // the rows of the last second
writeFileSync(join(out, 'console.log'), consoleLog.join('\n') + '\n')
await Promise.race([page.screenshot({ path: join(out, 'last.png') }).catch(() => {}), sleep(10000)])
if (!a['no-video']) {
  await cdp.send('Page.stopScreencast').catch(() => {})
  // each frame shown until the next one arrived: the video runs at the page's own pace, resampled to 30 fps
  const list = frameTimes.map((t, i) => `file '${String(i).padStart(6, '0')}.jpg'\nduration ${((frameTimes[i + 1] ?? t + 1 / 30) - t).toFixed(4)}`)
  writeFileSync(join(framesDir, 'list.txt'), list.join('\n') + '\n')
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', join(framesDir, 'list.txt'), '-vf', 'fps=30',
    '-c:v', 'libx264', '-crf', '18', '-preset', 'slow', '-pix_fmt', 'yuv420p', join(out, 'run.mp4')])
}
await Promise.race([browser.close().catch(() => {}), sleep(10000)])
await vite.close()
stop()
await stopped()
console.log(rows.slice(-pages.length).join('\n'), `| failed console lines: ${consoleLog.filter((l) => /error|warn|crash/i.test(l)).length}`)
process.exit(0)
