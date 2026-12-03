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
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark'
import { MOQtailClient, FullTrackName, Location, FilterType, GroupOrder } from 'moqtail'
// built by `wasm-pack build libs/gsmoq-rank-wasm --target web --release --out-dir pkg`
import initRanker, { Ranker } from '../../../libs/gsmoq-rank-wasm/pkg/gsmoq_rank_wasm.js'

const LOOP_MS = 100 // client.priority_loop_ms of config/gsmoqt.yaml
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

// stage: how far start-up got (e2e.mjs logs it)
const stats = { stage: 'catalog', objects: 0, gaussians: 0, bytes: 0, t0: performance.now(), failed: 0, evicted: 0 }
;(window as any).GSMOQ = stats
const hud = document.createElement('pre')
hud.style.cssText = `position:fixed;top:0;left:0;margin:4px;color:#fff;font:${Math.max(12, Math.round(innerHeight / 45))}px monospace;text-shadow:0 0 2px #000`
document.body.appendChild(hud)
const stage = (name: string, text: string) => {
  stats.stage = name
  hud.textContent = text
}
stage('catalog', `loading the catalog from ${data}`)
type Trace = { camera_angle_x: number; fps?: number; frames: { transform_matrix: number[][] }[] }
const getJson = async (u: string) => (await fetch(u)).json()
const catalogText = await (await fetch(data + 'catalog.json')).text()
const catalog = JSON.parse(catalogText)
const names: string[] = catalog.track_names
const trace: Trace | null = p.get('trace') ? await getJson(p.get('trace')!) : null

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
const got = new Float64Array(names.length)
const requestId: (bigint | undefined)[] = new Array(names.length)
// the meshes held per track by MoQ object id: what an eviction removes
const meshes: Map<number, { shown: SplatMesh | THREE.Points; rows: number }>[] = names.map(() => new Map())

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

async function receive(track: number, stream: ReadableStream<any>) {
  const reader = stream.getReader()
  for (;;) {
    const { value, done } = await reader.read()
    if (done) return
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
      mesh.dispose()
      continue
    }
    stats.gaussians += rows
    const shown = pointSize > 0 ? pointCloud(mesh) : mesh
    meshes[track].set(object, { shown, rows })
    scene.add(shown)
  }
}

// The buffer evicted the objects of `track` from `from` on: they leave the scene and the track's SUBSCRIBE ends.
function evict(track: number, from: number) {
  for (const [object, { shown, rows }] of meshes[track]) {
    if (object < from) continue
    stats.gaussians -= rows
    stats.evicted += 1
    scene.remove(shown)
    if (shown instanceof THREE.Points) shown.geometry.dispose()
    else shown.dispose()
    meshes[track].delete(object)
  }
  if (requestId[track] !== undefined) client.unsubscribe(requestId[track]!)
  requestId[track] = undefined
}

async function subscribe(track: number, prio: number) {
  const first = ranker?.first_object(track) ?? 0 // the first object not held: 0 unless the buffer kept the track's first objects
  const r = await client.subscribe({
    fullTrackName: FullTrackName.tryNew(ns, names[track]),
    priority: prio,
    groupOrder: GroupOrder.Ascending,
    forward: true,
    filterType: FilterType.AbsoluteStart,
    startLocation: new Location(0, first), // the relay serves the cached track from there
  })
  if (!('stream' in r)) {
    stats.failed += 1
    console.warn('SUBSCRIBE', names[track], r)
    return
  }
  requestId[track] = r.requestId
  ranker?.subscribed(track, prio)
  receive(track, r.stream)
}

let frame = 0
function pose(): number[] {
  if (trace) {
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
setInterval(() => {
  frame = Math.floor(((performance.now() - stats.t0) / 1000) * (trace?.fps ?? 30))
  if (!ranker) return
  const at = Float64Array.from(pose())
  const gone = ranker.evict(seconds(), at)
  for (let k = 0; k < gone.length; k += 2) evict(gone[k], gone[k + 1])
  const acts = ranker.tick(at, got)
  for (let k = 0; k < acts.length; k += 3) {
    const [kind, track, prio] = [acts[k], acts[k + 1], acts[k + 2]]
    if (kind === 0) subscribe(track, prio)
    else if (requestId[track] !== undefined)
      client.subscribeUpdate({ subscriptionRequestId: requestId[track]!, priority: prio })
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
  new PerformanceObserver((l) => l.getEntries().forEach((e) => (stalled += e.duration))).observe({ entryTypes: ['longtask'] })
let [fps, drawn, since] = [0, 0, performance.now()]
renderer.setAnimationLoop(() => {
  drawn += 1
  if (performance.now() - since >= 1000) {
    if (PerformanceObserver.supportedEntryTypes?.includes('longtask')) stall = `  main thread held ${stalled.toFixed(0)} ms of the last second`
    ;[fps, drawn, since, stalled] = [drawn, 0, performance.now(), 0]
  }
  if (trace) pose()
  keyboard()
  controls?.update()
  renderer.render(scene, camera)
  const s = (performance.now() - stats.t0) / 1000
  const held = bufferMb > 0 ? `  held ${((stats.gaussians * 236) / 1e6).toFixed(0)} of ${bufferMb} MB, ${stats.evicted} objects evicted` : ''
  hud.textContent = `${(stats.gaussians / 1e6).toFixed(2)} M Gaussians  ${(stats.bytes / 1e6).toFixed(1)} MB received  ${((stats.bytes * 8) / 1e6 / s).toFixed(1)} Mbit/s  ${s.toFixed(0)} s  ${fps} frames/s${held}\ndrawn by ${drawnBy}${stall}${recorded}`
})
