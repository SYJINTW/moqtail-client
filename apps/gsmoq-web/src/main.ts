// GS-MoQ web client: the client-ranked loop of `client -c client-ranked` in a browser. The ranking is the Rust
// client's own code compiled to WASM (libs/gsmoq-rank-wasm); this file only moves bytes and draws them.
// URL parameters: relay (https://host:port/), hash (base64 SHA-256 of the relay's certificate, for a self-signed one),
// data (URL of the dataset folder: catalog.json, tile_model_online_<model>.json, model_<model>.txt = the trees its model_txt names), trace (optional camera path
// JSON, replayed at its fps; without it the mouse moves the camera), ns (namespace, default mymoqtail),
// rank=all (no ranking: every track once at priority 128, as the Rust client's --guard), box=extent (the tile quality model
// trained on the tiles' extent boxes: tile_model_online_extent.json and model_extent.txt, and the in-view test on those boxes),
// model (the exported tile quality model, the Rust client's --tile-model-variant; default view_margins = ours: fitted on every tile with the
// box's angles to the view's sides, ranked without the box test; model= (empty): the scene's own behind the box test, tile_model_online.json and model.txt).
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { PackedSplats, SparkRenderer, SplatMesh } from '@sparkjsdev/spark'
import { MOQtailClient, FullTrackName, Location, FilterType, FetchType, GroupOrder, RecvStream } from 'moqtail'
// built by `wasm-pack build libs/gsmoq-rank-wasm --target web --release --out-dir pkg`
import initRanker, { Ranker } from '../../../libs/gsmoq-rank-wasm/pkg/gsmoq_rank_wasm.js'

const LOOP_MS = 300 // client.priority_loop_ms of config/gsmoqt.yaml: ranking, priority updates and the buffer step, as the Rust client
const p = new URLSearchParams(location.search)
// the launcher's page server knows the relay it started (vite.config.ts /relay.json); the URL's relay and hash win
const served: { relay?: string; hash?: string } = p.get('relay') ? {} : await fetch('/relay.json').then((r) => (r.ok ? r.json() : {})).catch(() => ({}))
const relay = p.get('relay') ?? served.relay ?? 'https://localhost:4433/'
const hash = p.get('hash') ?? served.hash
const data = (p.get('data') ?? '/data/').replace(/\/?$/, '/')
const ns = p.get('ns') ?? 'mymoqtail'
// limit on what the page holds, MB of decoded Gaussians (236 B each, as the Rust client's --buffer-mb); 0 = none. 250 unless the URL
// says otherwise (user 2026-12-03): a laptop without a separate GPU lost the tab at about 2.5 M Gaussians (590 MB)
const bufferMb = Number(p.get('buffer_mb') ?? 250)
// requests= in the URL: most SUBSCRIBEs open at once. A browser lets the relay hold a limited number of streams open (Chromium: the relay
// got 101 open of the 565 it wanted, Campus 2026-12-03) and a SUBSCRIBE's stream stays open until the page ends it; 90 leaves room for
// the streams of requests just ended. Measured range: output/experiments/2026-12-03_web_client_campus_stress.
// request= in the URL: how a tile is asked for. fetch (default): a Standalone FETCH of the tile's one group from the first object not held, as the
// Rust viewers (draft-18: objects that already exist come by FETCH; its stream ends by itself after the last object). subscribe: a
// SUBSCRIBE from that object, which only a relay that replays its cache on SUBSCRIBE (ours) serves, and whose stream stays open.
const byFetch = (p.get('request') ?? 'fetch') === 'fetch'
const maxRequests = Math.max(1, Math.floor(Number(p.get('requests') ?? 90)) || 90)

// stage: how far start-up got (e2e.mjs logs it)
// asked: SUBSCRIBEs sent, answered: of those, the ones the relay answered (accepted or not); objects: received; refused: of those, the ones the buffer did not take; frames: drawn; longtask_ms: time the main thread was held by
// tasks over 50 ms (Chromium only); all counted from the start, so a reader takes differences
// stuck: SUBSCRIBEs unanswered for over 5 s right now
// meshes, textures, programs, js_heap_mb: what the page holds for drawing (renderer batches in the scene, three.js's count of GPU
// textures and of compiled shader programs, the JavaScript heap; Chromium only)
// streams_*: the client library's count of incoming data streams (accepted, read to their end, reset by the relay, stopped by the page
// when it ended their request, left by a handler that threw); sent: requests whose SUBSCRIBE or FETCH this side has written (asked counts them before that)
const stats = { stage: 'catalog', streams_accepted: 0, streams_ended: 0, streams_reset: 0, streams_stopped: 0, streams_failed: 0, streams_waiting: 0, stream_mb_read: 0, sent: 0, meshes: 0, textures: 0, programs: 0, js_heap_mb: 0, stuck: 0, asked: 0, answered: 0, objects: 0, refused: 0, gaussians: 0, bytes: 0, t0: performance.now(), failed: 0, evicted: 0, frames: 0, longtask_ms: 0 }
;(window as any).GSMOQ = stats
const hud = document.createElement('pre')
hud.style.cssText = `position:fixed;top:0;left:0;margin:4px;color:#fff;font:${Math.max(12, Math.round(innerHeight / 45))}px monospace;text-shadow:0 0 2px #000`
document.body.appendChild(hud)
const stage = (name: string, text: string) => {
  stats.stage = name
  hud.textContent = text
}
stage('catalog', `loading the catalog from ${data}`)
type Trace = { camera_angle_x: number; fps?: number; frames: { t?: number; transform_matrix: number[][] }[] }
const getJson = async (u: string) => (await fetch(u)).json()
const catalogText = await (await fetch(data + 'catalog.json')).text()
const catalog = JSON.parse(catalogText)
const names: string[] = catalog.track_names
const trace: Trace | null = p.get('trace') ? await getJson(p.get('trace')!) : null
// a path's rate: its own fps, else its frames' times (the session paths of data/traces carry t and no fps), else 30
const traceFps = trace?.fps ?? (trace?.frames[1]?.t ? 1 / trace.frames[1].t : 30)

const width = innerWidth, height = innerHeight
const fovX = trace?.camera_angle_x ?? Math.PI / 2
const renderer = new THREE.WebGLRenderer({ preserveDrawingBuffer: true })
// scale= in the URL: the share of the window's pixels drawn per side (0.5 = a quarter of the pixels, shown enlarged), for a
// graphics chip that cannot fill the window with splats fast enough. The ranking still sees the window's size.
renderer.setPixelRatio(Number(p.get('scale') ?? 1))
renderer.setSize(width, height)
document.body.appendChild(renderer.domElement)
const scene = new THREE.Scene()
scene.add(new SparkRenderer({ renderer }))
// NeRF camera-to-world = three.js camera convention (looks along -z, y up); three wants the vertical field of view
const camera = new THREE.PerspectiveCamera((2 * Math.atan(Math.tan(fovX / 2) / (width / height)) * 180) / Math.PI, width / height, 0.01, 1000)
// Free view: the scene's own up (catalog `up`; near -y in the Mip-NeRF 360 scenes, so three's +y showed them upside down), set before
// the orbit control reads it; start 5 units out along the catalog's first horizontal direction, a little above, looking at the origin
if (!trace && catalog.up) camera.up.fromArray(catalog.up)
const controls = trace ? null : new OrbitControls(camera, renderer.domElement)
if (!trace) camera.position.fromArray(catalog.azimuth_basis?.[0] ?? [0, 0, 1]).multiplyScalar(5).addScaledVector(camera.up, 1)

async function makeRanker() {
  if (p.get('rank') === 'all') return null
  await initRanker()
  const ext = p.get('box') === 'extent' ? '_extent' : ''
  const model = ext ? '' : (p.get('model') ?? 'view_margins') // the model on the extent boxes exists only behind the box test
  const suffix = ext + (model ? `_${model}` : '')
  const specText = await (await fetch(data + `tile_model_online${suffix}.json`)).text()
  const modelText = await (await fetch(data + `model${suffix}.txt`)).text()
  return new Ranker(catalogText, specText, modelText, width, height, fovX, 'share', ext ? 'extent' : 'cell')
}
stage('ranker', 'loading the tile quality model')
const ranker = await makeRanker()
if (ranker && bufferMb > 0) ranker.set_buffer(bufferMb)
// the Rust client's per-viewer logs (gsmoq_rank::logs), taken by e2e.mjs once a second
ranker?.enable_logs()
;(window as any).GSMOQ_LOGS = () => ranker?.take_logs() ?? []
ranker?.set_max_requests(maxRequests)
stage('connect', `connecting to the relay at ${relay} (QUIC over UDP: the port must be reachable from this machine)`)

const client = await MOQtailClient.new({
  url: relay,
  transportOptions: hash
    ? { serverCertificateHashes: [{ algorithm: 'sha-256', value: Uint8Array.from(atob(hash), (c) => c.charCodeAt(0)) }] }
    : {},
}).catch((e) => {
  hud.textContent = `cannot reach the relay at ${relay}: ${e}`
  throw e
})
stage('streaming', '')
// unread=leave in the URL: a data stream the client library will not read is left open instead of cancelled (the library's switch)
client.cancelUnreadDataStreams = p.get('unread') !== 'leave'
// a call into the client library that fails without anyone waiting for it, and the library ending the session by itself
addEventListener('unhandledrejection', (e) => console.error(`unhandled: ${e.reason?.message ?? e.reason}`))
client.onSessionTerminated = (e: unknown) => console.error(`session ended by the client library: ${(e as Error)?.message ?? e}`)
const got = new Float64Array(names.length)
const requestId: (bigint | undefined)[] = new Array(names.length)
// the meshes held per track by MoQ object id: what an eviction removes
const meshes: Map<number, { shown: SplatMesh | THREE.Points | null; rows: number }>[] = names.map(() => new Map())
// batch= in the URL: tu (default) = one renderer batch (a Spark `SplatMesh`) per TU (a MoQ object of 1,024 Gaussians); tile = one per tile: an arriving
// object's Gaussians are appended to its tile's storage and an eviction cuts the tile's tail off (a tile's held objects are its first
// ones, in order). Thousands of small batches cost the page memory and frames (output/experiments/2026-12-03_web_client_campus_stress).
const byTile = p.get('batch') === 'tile'
const tiles: (SplatMesh | undefined)[] = []
const SH_WORDS: [1 | 2 | 3, number, 'sh1' | 'sh2' | 'sh3'][] = [[1, 2, 'sh1'], [2, 4, 'sh2'], [3, 4, 'sh3']] // Spark's words per Gaussian

function append(track: number, mesh: SplatMesh, rows: number) {
  const from = mesh.packedSplats!
  if (!tiles[track]) scene.add((tiles[track] = new SplatMesh({ packedSplats: new PackedSplats({ splatEncoding: from.splatEncoding }) })))
  const to = tiles[track]!.packedSplats!
  const at = to.numSplats
  to.ensureSplats(at + rows).set(from.packedArray!.subarray(0, 4 * rows), 4 * at)
  for (const [level, words, key] of SH_WORDS) {
    const sh = (from.extra as any)[key] as Uint32Array | undefined
    if (sh) to.ensureSplatsSh(level, at + rows).set(sh.subarray(0, words * rows), words * at)
  }
  resize(track, at + rows)
  mesh.dispose()
}

function resize(track: number, rows: number) {
  const tile = tiles[track]!
  tile.packedSplats!.numSplats = rows
  tile.packedSplats!.needsUpdate = true
  tile.updateVersion()
  if (rows > 0) return
  scene.remove(tile)
  tile.dispose()
  tiles[track] = undefined
}

// points= in the URL: no splatting. Each Gaussian is drawn as one opaque point of that many pixels at its centre, in its base
// colour: no blending and no depth sort, for a graphics chip that cannot fill the window with splats.
const pointSize = Number(p.get('points') ?? 0)
const pointMaterial = new THREE.PointsMaterial({ size: pointSize, sizeAttenuation: false, vertexColors: true })
function pointCloud(mesh: SplatMesh): THREE.Points {
  const n = mesh.packedSplats!.numSplats
  const [position, color] = [new Float32Array(3 * n), new Float32Array(3 * n)]
  mesh.packedSplats!.forEachSplat((i, center, _scales, _quaternion, _opacity, rgb) => {
    center.toArray(position, 3 * i)
    rgb.convertSRGBToLinear().toArray(color, 3 * i)
  })
  mesh.dispose()
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(position, 3))
  geometry.setAttribute('color', new THREE.BufferAttribute(color, 3))
  return new THREE.Points(geometry, pointMaterial)
}
const seconds = () => (performance.now() - stats.t0) / 1000

async function receive(track: number, stream: ReadableStream<any>, id: bigint) {
  const reader = stream.getReader()
  let last = -1
  for (;;) {
    // a stream the relay reset (its own FETCH upstream failed) ends like one that broke off
    const { value, done } = await reader.read().catch((e) => (console.warn(`stream of ${names[track]}: ${e}`), { value: undefined, done: true }))
    if (done) {
      // a FETCH's stream ended: the request is over; short of the track's last object it is asked again
      if (requestId[track] !== id) return
      requestId[track] = undefined
      if (last < catalog.object_weight[track].length - 1) ranker?.failed(track)
      return
    }
    last = Number(value.location.object)
    const payload: Uint8Array | null = value.payload
    if (!payload) continue
    got[track] += payload.length
    stats.bytes += payload.length
    stats.objects += 1
    const mesh = new SplatMesh({ fileBytes: payload })
    await mesh.initialized
    const [object, rows] = [Number(value.location.object), mesh.packedSplats!.numSplats]
    // the buffer refuses an object of a track it evicted meanwhile, and one it holds
    if (ranker && !ranker.object(seconds(), track, object, rows, payload.length)) {
      stats.refused += 1
      mesh.dispose()
      continue
    }
    stats.gaussians += rows
    if (byTile && pointSize === 0) {
      append(track, mesh, rows)
      meshes[track].set(object, { shown: null, rows })
    } else {
      const shown = pointSize > 0 ? pointCloud(mesh) : mesh
      meshes[track].set(object, { shown, rows })
      scene.add(shown)
    }
    // the track's last object: its SUBSCRIBE ends, so the relay closes the stream and the browser can take another
    // (only while this stream's request is the track's current one: an older stream may still deliver)
    if (!byFetch && object === catalog.object_weight[track].length - 1 && requestId[track] === id) endRequest(track)
  }
}

function endRequest(track: number) {
  const id = requestId[track]
  requestId[track] = undefined
  if (id !== undefined) (byFetch ? client.fetchCancel(id) : client.unsubscribe(id)).catch((e) => console.error(`ending the request of ${names[track]}: ${e}`))
}

// The buffer evicted the objects of `track` from `from` on: they leave the scene and the track's SUBSCRIBE ends.
function evict(track: number, from: number) {
  for (const [object, { shown, rows }] of meshes[track]) {
    if (object < from) continue
    stats.gaussians -= rows
    stats.evicted += 1
    if (shown) {
      scene.remove(shown)
      if (shown instanceof THREE.Points) shown.geometry.dispose()
      else shown.dispose()
    }
    meshes[track].delete(object)
  }
  if (tiles[track]) resize(track, [...meshes[track].values()].reduce((sum, m) => sum + m.rows, 0))
  endRequest(track)
}

// when each SUBSCRIBE still without an answer was sent: a request the relay or the client library never answers keeps its request
// slot for good, and with every slot gone the page asks for nothing and evicts nothing (2 of 28 Campus runs, 2026-12-03)
const unanswered = new Map<number, number>()
setInterval(() => {
  const late = [...unanswered].filter(([, t]) => performance.now() - t > 5000)
  if (late.length > stats.stuck) console.warn(`SUBSCRIBE unanswered for 5 s: ${late.map(([i]) => names[i]).join(' ')}`)
  if (late.length && !stats.stuck) { // the data streams the page holds when its requests stop being answered: what each has read, how long ago
    const now = performance.now()
    console.warn(`open data streams at the first unanswered request: ${JSON.stringify([...client.openDataStreams].map((r) => ({ alias: String((r.header as any).trackAlias ?? ''), kb: Math.round(r.bytes / 1e3), idle_ms: Math.round(now - r.lastReadAt), waiting: r.readWaiting })))}`)
  }
  stats.stuck = late.length
}, 1000)

async function subscribe(track: number, prio: number) {
  const first = ranker?.first_object(track) ?? 0 // the first object not held: 0 unless the buffer kept the track's first objects
  stats.asked += 1
  const sent = performance.now()
  unanswered.set(track, sent)
  const fullTrackName = FullTrackName.tryNew(ns, names[track])
  const start = new Location(0, first) // the relay serves the cached track from there
  const asked = byFetch
    ? client.fetch({ priority: prio, groupOrder: GroupOrder.Ascending, typeAndProps: { type: FetchType.Standalone, props: { fullTrackName, startLocation: start, endLocation: new Location(0, 0) } } })
    : client.subscribe({ fullTrackName, priority: prio, groupOrder: GroupOrder.Ascending, forward: true, filterType: FilterType.AbsoluteStart, startLocation: start })
  const r: any = await asked.catch((e) => e)
  stats.answered += 1
  if (unanswered.get(track) === sent) unanswered.delete(track)
  if (!('stream' in r)) {
    stats.failed += 1
    console.warn(byFetch ? 'FETCH' : 'SUBSCRIBE', names[track], r)
    ranker?.failed(track) // it keeps no request slot and is asked again
    return
  }
  requestId[track] = r.requestId
  ranker?.subscribed(track, prio, (sent - stats.t0) / 1000, Number(r.requestId))
  receive(track, r.stream, r.requestId)
}

// the camera path's frame of now, so the replay moves every drawn frame whatever the loop's period
function pose(): number[] {
  if (trace) {
    const frame = Math.floor(((performance.now() - stats.t0) / 1000) * traceFps)
    const f = trace.frames[Math.min(frame, trace.frames.length - 1)].transform_matrix
    // position and rotation, not only the world matrix: Spark reads the camera's own fields
    new THREE.Matrix4().fromArray(f.flat()).transpose().decompose(camera.position, camera.quaternion, camera.scale)
    camera.updateMatrixWorld()
    return f.flat()
  }
  camera.updateMatrixWorld()
  return camera.matrixWorld.clone().transpose().toArray() // row-major
}

if (!ranker) names.forEach((_, i) => subscribe(i, 128))
// The viewport predictor sees the pose at our camera paths' rate (15 a second), as the Rust client sees each frame of its path;
// the buffer values tiles at it and 4 poses predicted up to 1 s ahead.
setInterval(() => ranker?.see(seconds(), Float64Array.from(pose())), 1000 / 15)
setInterval(() => {
  if (!ranker) return
  const at = Float64Array.from(pose())
  const gone = ranker.evict(seconds(), at)
  for (let k = 0; k < gone.length; k += 2) evict(gone[k], gone[k + 1])
  const acts = ranker.tick(seconds(), at, got)
  for (let k = 0; k < acts.length; k += 3) {
    const [kind, track, prio] = [acts[k], acts[k + 1], acts[k + 2]]
    if (kind === 0) subscribe(track, prio)
    else if (requestId[track] !== undefined)
      (byFetch ? client.fetchUpdate(requestId[track]!, prio) : client.subscribeUpdate({ subscriptionRequestId: requestId[track]!, priority: prio })).catch((e) =>
        console.error(`priority update of ${names[track]}: ${e}`),
      )
  }
}, LOOP_MS)

// record= in the URL: the viewer's pose, 15 times a second (our camera paths' rate), as a camera path file of the kind the page
// replays (trace=) and the renderer and scorer read (data/traces: camera_angle_x, frames[].transform_matrix = NeRF camera-to-world,
// row-major, the camera looking along -z with y up). Sent whole to the page server every 5 s, which keeps it as <name>.json;
// record=1 names it by start time and a random tag, record=<name> by that name.
const RECORD_FPS = 15
let recorded = ''
if (p.get('record')) {
  const tag = p.get('record') === '1' ? `${new Date().toISOString().replace(/\D/g, '').slice(0, 14)}_${Math.random().toString(36).slice(2, 8)}` : p.get('record')!
  const path = { camera_angle_x: fovX, fps: RECORD_FPS, image_size: [width, height], scene: catalog.scene, started: new Date().toISOString(), frames: [] as object[] }
  const start = performance.now()
  setInterval(() => {
    const m = pose()
    path.frames.push({ frame_index: path.frames.length, t: (performance.now() - start) / 1000, transform_matrix: [0, 4, 8, 12].map((r) => m.slice(r, r + 4)) })
  }, 1000 / RECORD_FPS)
  setInterval(async () => {
    const r = await fetch(`/record/${tag}`, { method: 'PUT', body: JSON.stringify(path) }).catch(() => null)
    recorded = `\nrecording ${path.frames.length} poses as ${tag}.json${r?.ok ? '' : ' (NOT SAVED: the page server refused it)'}`
  }, 5000)
}

// Keyboard beside the mouse: W A S D move, Q E down and up, arrows turn, Shift faster. The orbit centre moves with the camera.
const MOVE_PER_S = 1.0 // scene units
const TURN_PER_S = 0.8 // rad
const keys = new Set<string>()
addEventListener('keydown', (e) => keys.add(e.code))
addEventListener('keyup', (e) => keys.delete(e.code))
addEventListener('blur', () => keys.clear())
const clock = new THREE.Clock()
// position and view direction (the key test of e2e reads it)
;(window as any).GSMOQ_CAMERA = () => [camera.position.toArray(), camera.getWorldDirection(new THREE.Vector3()).toArray()]
function keyboard() {
  const dt = clock.getDelta()
  if (!controls || !keys.size) return
  const axis = (plus: string, minus: string) => Number(keys.has(plus)) - Number(keys.has(minus))
  const forward = camera.getWorldDirection(new THREE.Vector3())
  const right = new THREE.Vector3().crossVectors(forward, camera.up).normalize()
  const step = new THREE.Vector3()
    .addScaledVector(forward, axis('KeyW', 'KeyS'))
    .addScaledVector(right, axis('KeyD', 'KeyA'))
    .addScaledVector(camera.up, axis('KeyE', 'KeyQ'))
    .multiplyScalar(MOVE_PER_S * dt * (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 4 : 1))
  camera.position.add(step)
  // turning in place: the orbit centre swings around the camera
  const look = controls.target.clone().add(step).sub(camera.position)
  look.applyAxisAngle(camera.up, axis('ArrowLeft', 'ArrowRight') * TURN_PER_S * dt)
  look.applyAxisAngle(right, axis('ArrowUp', 'ArrowDown') * TURN_PER_S * dt)
  controls.target.copy(camera.position).add(look)
}

// What a slow page is slow at, read on the device itself: who draws (a software renderer's name here means the browser is not
// using the graphics chip) and how long the main thread was held by tasks over 50 ms in the last second (Chromium only)
const gl = renderer.getContext()
const info = gl.getExtension('WEBGL_debug_renderer_info')
const drawnBy = info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)
let [stalled, stall] = [0, '']
if (PerformanceObserver.supportedEntryTypes?.includes('longtask'))
  new PerformanceObserver((l) => l.getEntries().forEach((e) => ((stalled += e.duration), (stats.longtask_ms += e.duration)))).observe({ entryTypes: ['longtask'] })
// the graphics memory ran out, or the browser took the context away: nothing is drawn from here on
renderer.domElement.addEventListener('webglcontextlost', () => (stats.stage = 'context_lost'))
let [fps, drawn, since] = [0, 0, performance.now()]
renderer.setAnimationLoop(() => {
  drawn += 1
  stats.frames += 1
  if (performance.now() - since >= 1000) {
    if (PerformanceObserver.supportedEntryTypes?.includes('longtask')) stall = `  main thread held ${stalled.toFixed(0)} ms of the last second`
    ;[fps, drawn, since, stalled] = [drawn, 0, performance.now(), 0]
    const ds = client.dataStreams
    Object.assign(stats, { streams_accepted: ds.accepted, streams_ended: ds.ended, streams_reset: ds.reset, streams_stopped: ds.stopped, streams_failed: ds.failed, streams_waiting: ds.waiting, stream_mb_read: Math.round(RecvStream.bytesRead / 1e4) / 100, sent: client.requestStreamsOpened, meshes: scene.children.length, textures: renderer.info.memory.textures, programs: renderer.info.programs?.length ?? 0, js_heap_mb: Math.round(((performance as any).memory?.usedJSHeapSize ?? 0) / 1e6) })
  }
  if (trace) pose()
  keyboard()
  controls?.update()
  renderer.render(scene, camera)
  const s = (performance.now() - stats.t0) / 1000
  const held = bufferMb > 0 ? `  held ${((stats.gaussians * 236) / 1e6).toFixed(0)} of ${bufferMb} MB, ${stats.evicted} objects evicted` : ''
  hud.textContent = `${(stats.gaussians / 1e6).toFixed(2)} M Gaussians  ${(stats.bytes / 1e6).toFixed(1)} MB received  ${((stats.bytes * 8) / 1e6 / s).toFixed(1)} Mbit/s  ${s.toFixed(0)} s  ${fps} frames/s${held}\ndrawn by ${drawnBy}${stall}${recorded}`
})
