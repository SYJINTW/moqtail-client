# GS-MoQ web client

A browser viewer of GS-MoQ: WebTransport to the relay (`libs/moqtail-ts`), our client-ranked ranking compiled from the
Rust client's own code (`libs/gsmoq-rank` via `libs/gsmoq-rank-wasm`), decode and render with Spark (`@sparkjsdev/spark`,
Three.js): each MoQ object (TU) is one SPZ file and becomes one `SplatMesh`.

## Run it on a Linux machine (relay, server and browser on one machine)

```
git clone -b web-demo git@github.com:SYJINTW/moqtail-client.git && cd moqtail-client
cargo build --release -p relay -p origin-edge          # no CUDA needed for these two
sudo sysctl -w net.core.rmem_max=7500000                 # relay and server refuse to start below it
rustup target add wasm32-unknown-unknown && cargo install wasm-pack
wasm-pack build libs/gsmoq-rank-wasm --target web --release --out-dir pkg
npm install --ignore-scripts && (cd libs/moqtail-ts && npx tsdown)
# a dataset: the client-ranked SPZ dataset of a scene, links followed, plus the tile model's trees as model.txt
rsync -aL mario:/mnt/data1/samk/gs-quic/GS-MOQT/data/bicycle_client_tiles_energy_surface_spz8-8/ ~/gsmoq/bicycle/
scp mario:/mnt/data1/samk/gs-quic/GS-MOQT/data/large_scene_prep/bicycle/tile_model_client_energy/surface_area_weight_per_tile.txt ~/gsmoq/bicycle/model.txt   # tile_model_online.json's model_txt (the model behind the box test: `&model=` in the URL, e2e.mjs --model '')
scp mario:/mnt/data1/samk/gs-quic/GS-MOQT/data/large_scene_prep/bicycle/tile_model_client_energy_view_margins/surface_area_weight_per_tile.txt ~/gsmoq/bicycle/model_view_margins.txt   # ours' model, the page's default: fitted on every tile with the box's angles, ranked without the box test
scp mario:/mnt/data1/samk/gs-quic/GS-MOQT/data/large_scene_prep/bicycle/tile_model_client_energy_extent/surface_area_weight_per_tile.txt ~/gsmoq/bicycle/model_extent.txt   # the model on the tiles' extent boxes (e2e.mjs --box extent)
cd apps/gsmoq-web && node e2e.mjs --serve --data ~/gsmoq/bicycle --out /tmp/gsmoq
```

Open the printed `http://localhost:...` URL in Chrome (or Safari 26.4+). It carries the relay's certificate hash, so no
certificate setup is needed. Drag to orbit; `&trace=/trace.json` with `--trace <camera path json>` replays a path instead.

## Laptop browser, relay and server on another machine

On the server machine: `node e2e.mjs --serve --host <its name> --data <dataset> --out <dir>`; it needs UDP port 4790
reachable from the laptop. On the laptop: `ssh -L 5190:localhost:5190 <server machine>`, then open the printed URL
(the page must come from localhost: WebTransport needs a secure context).

## A laptop without a GPU: the browser on the server machine too

`node e2e.mjs --inspect 9222 --size 1280x720 --data <dataset> --out <dir>` keeps the page open in headless Chromium on the
server machine's GPU (the page held 4.8 GB of GPU memory at 4.8 M Gaussians) with Chrome's remote debugging on TCP 9222, localhost only.
On the laptop: `ssh -L 9222:localhost:9222 <server machine>`, open `chrome://inspect` in Chrome, Configure, add
`localhost:9222`, then inspect the page listed under Remote Target: its view is shown and takes the mouse.

## Headless check

`node e2e.mjs --data <dataset> --trace <camera path json> --seconds 30 --out <dir>` (Playwright Chromium on the GPU):
`stats.csv` (Gaussians, objects, bytes once a second), `last.png`, `run.mp4` (every frame the page drew, `--size`, default
1920x1080), the relay's and publisher's logs.
`--rank all` subscribes every track at priority 128 instead of ranking.
