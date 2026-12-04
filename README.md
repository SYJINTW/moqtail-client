# MOQtail Client — Volumetric Video Streaming

This repository is a fork of [MOQtail](https://github.com/moqtail/moqtail) that extends the Rust reference client (`apps/client`) into a research testbed for streaming **volumetric video** (3D Gaussian Splatting, LMG, and mesh-based scenes) over [MoQ Transport](https://datatracker.ietf.org/doc/draft-ietf-moq-transport/) (MOQT). It adds a viewport- and network-aware adaptive streaming pipeline, GPU rendering backends, and tooling for capturing and evaluating playback, on top of the upstream MOQtail protocol library and relay.

**Keep this README fresh: update it in the same change as the code (user 2026-11-14).** Allowed values of every flag are enums in the code (`apps/*/src/cli.rs`, `apps/relay/src/server/config.rs`) and shown by `--help`; this file does not list them. Agent-facing code map: `CLAUDE.md`.

This README covers the three programs used by the testbed. For the upstream protocol library and the TypeScript client, see [README.old.md](README.old.md). The client README as it stood on `main` before the testbed rewrite (YC's, commit dce0d94 "Update readme": LapisGS, LMG and mesh renderers, live window) is kept in [README_old.md](README_old.md).

## The three programs

All three are built from this one Cargo workspace (until 2026-10-28 the publisher and relay lived in the separate `moqtail-server` and `moqtail-relay` forks):

| Program | Source | Role |
| --- | --- | --- |
| `target/release/relay` | `apps/relay` | MoQ relay. The only program that listens; the other two connect to it. Forwards and caches objects, orders streams by priority, optional per-subscriber bandwidth cap. |
| `target/release/origin-edge` | `apps/origin-edge` | `-c publish-namespace`: the **server**. Serves a tiled scene directory as MoQ tracks. (`-c edge` is our research mode: it needs the Gaussian selector, `../edge/scheduler.py`, in the GS-MOQT workspace; see `CLAUDE.md`.) No CUDA needed. |
| `target/release/client` | `apps/client` | `-c subscribe` (YC's tile request loop), `-c client-ranked` and `-c server-ranked` (our two delivery policies): the **client**. Decides which tiles/layers to request, receives and decodes them; every MoQ object decodes on its own, so any subset of a track's objects renders. In our modes the viewer (3DGS renderer) is a separate process that renders live from what the client has received (GS-MOQT `edge/live_viewer.py`); `-c subscribe` renders inside the client and needs CUDA. Its own `-c publish-namespace` is the upstream demo that sends synthetic bytes: use `origin-edge` as the server. |

MoQ terms used below: a **track** is one named stream of data (here: one layer of one tile, e.g. `tile_0_1_0_2`); tracks are grouped under a **namespace** (`mymoqtail`). **SUBSCRIBE** asks for a track's data, now and as it is published; **FETCH** asks once for a range that already exists (only what the relay holds).

## What lives outside this repository

The relay, the server's `-c publish-namespace` and the client's `-c subscribe` run from this repository alone (build below, a scene directory, a camera path). Everything our experiments add on top lives in the GS-MOQT harness, a private repository with this one as its `moqtail-client/` folder. On mario it is `/mnt/data1/samk/gs-quic/GS-MOQT` (setup: its `.claude/docs/SETUP.md`); ask samk for access:

- `origin-edge -c edge` (server-ranked sender) asks a Gaussian selector over a Unix socket: `edge/scheduler.py`.
- `client -c client-ranked` and `-c server-ranked` stream the harness's datasets: SPZ-coded tiles with a `catalog.json` (`--catalog`) and, for the quality buffer, `tile_model_online.json` (`--tile-model`), made by the scripts in `data/` (`data/export_tile_model.py`). The datasets themselves are not in either repository (they are on mario under the harness's `data/`).
- Rendering in those modes is a separate process, `edge/live_viewer.py`; the launch of a run (`edge/run_round.py`, `edge/methods.py`), the link cap (`shaper/gsmoqt-shape`, root) and the scorers (`edge/eval_scene.py`, `edge/score_runs.py`) are harness scripts too.

## What the client does

`apps/client` is a single Rust binary (`client`) that can act as a MOQT publisher, subscriber, or fetcher. Its main use case in this fork is the **subscriber pipeline** for volumetric video playback:

- Subscribes to per-tile / per-layer tracks published under a namespace and reconstructs a volumetric scene frame by frame.
- Predicts the viewer's future viewport and the available network throughput, then decides which tiles/layers to subscribe to or drop under a bandwidth budget (see [apps/client/ARCHITECTURE.md](apps/client/ARCHITECTURE.md)).
- Decodes incoming payloads (raw, gzip, or Draco-compressed) and renders them with a pluggable GPU backend:
  - **Original** — reference 3D Gaussian Splatting rasterizer
  - **LapisGS** — layered/progressive 3DGS rasterizer
  - **LMG** — mesh-anchored Gaussian splats ([libs/lmg-format](libs/lmg-format/README.md))
  - **Mesh** — textured triangle mesh, rendered with `wgpu`
- Either shows the result live in a window (`minifb`) or dumps decoded frames to PNG files for offline playback/analysis.
- Logs per-download and per-render statistics to CSV for later analysis.

Both raw QUIC (`moqt://`) and WebTransport (`https://`) are supported, since the relay demultiplexes both on the same port.

## Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) (edition 2024 toolchain)
- A CUDA toolchain (`nvcc`) and an NVIDIA GPU — the Original, LapisGS, and LMG renderer backends are compiled as CUDA static libraries in [apps/client/build.rs](apps/client/build.rs)
- The vendored submodules under `apps/client/submodules/` (`diff-gaussian-rasterization`, `diff-gaussian-rasterization-lapisgs`, `diff-gaussian-rasterization-lmg`) must be checked out before compiling the client; `Draco-for-3DGS` only for Draco-coded datasets, built (a `libdraco.a` in `Draco-for-3DGS/build_dir`) and compiled in with `cargo build --features client/draco`
- `ffmpeg`, if you want to turn dumped frames into a video
- A UDP receive buffer of 7.5 MB: all three programs refuse to start when Linux caps it lower. Once per machine: `echo net.core.rmem_max=7500000 | sudo tee /etc/sysctl.d/90-gsmoqt-udp.conf && sudo sysctl --system`.
- Relay certificates: `apps/relay/cert/{cert,key}.pem` are gitignored, so a clone has none; make them as in [apps/relay/cert/README.md](apps/relay/cert/README.md) (clients pass `--no-cert-validation`).

> The CUDA build flags in `build.rs` default to `-arch=sm_86` (RTX 30-series). If you have a different GPU generation, edit that flag to match your architecture (e.g. `sm_75` for RTX 20-series, `sm_89` for RTX 40-series) before building.

## Building

```bash
cargo build --release -p relay -p origin-edge -p client
```

This builds `target/release/{relay,origin-edge,client}` with their workspace libraries (`libs/moqtail-rs`, and for the client `libs/lmg-format`, `libs/spatial-math`).

- If `nvcc` rejects your default C++ compiler (CUDA 12.0 with g++-13 does), point it at an older one: `CXX=g++-12 cargo build ...`. `cc` passes `CXX` to nvcc as `-ccbin`.
- `apps/client/submodules/Draco-for-3DGS` has no `.gitmodules` entry, so it clones empty. Only for `--features client/draco`: get it from `git@github.com:SYJINTW/Draco-for-3DGS.git` (commit `eb02f2ae`) and build `build_dir/libdraco.a` with `cmake -S . -B build_dir -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON && cmake --build build_dir -j`.
- Tests: `cargo test --release -p relay -p origin-edge -p moqtail` and `cargo test --release -p client`.

## Running a relay

The client needs a MOQtail relay to talk to. From the workspace root:

```bash
./target/release/relay --port 4433     # certs default to apps/relay/cert/{cert,key}.pem, relative to the repo root
```

Useful relay flags: `--write-kbps-limit <kbps>` caps each subscriber's download rate (`--write-kbps-exempt-first N` leaves the first N connections uncapped, e.g. the server); `--cache-expiration-minutes <m>` (default 1) sets how long objects stay in the relay cache.

See [apps/relay/cert/README.md](apps/relay/cert/README.md) for generating local certificates, and [README.old.md](README.old.md) for the relay's Docker image.

## Streaming a tiled 3DGS scene: server → relay → client

Start the three programs in this order, each in its own terminal, from the repo root.

**Scene directory** (what the server serves): `scene_manifest.json` plus one folder per tile, `tile_x_y_z/tile_x_y_z_L.ply` for layer `L` (`.ply.gz` / `.drc` with `codec` gzip / draco). The manifest lists each tile's bounding box and, per layer, `track_name` (`tile_x_y_z_L`, exactly five `_`-separated parts), `num_points`, `size_bytes` and `dependency`. `rasterizer.backend` picks the client's renderer (the values are the enum `RasterizerType` in `apps/client/src/models.rs`).

**Camera path** (what the client plays): a NeRF/Blender `transforms.json` (`camera_angle_x`, `frames[].transform_matrix`). The client renders one frame per pose at `--fps`; if frames carry a time `t`, its rate must match `--fps`.

```bash
# 1. relay
./target/release/relay --port 4433

# 2. server: serves the scene directory under namespace mymoqtail
MOQ_DATASET_DIR=/path/to/scene ./target/release/origin-edge -c publish-namespace \
  --namespace mymoqtail --no-cert-validation --send-policy in_order

# 3. client: requests tiles by the Tile-Based policy, renders the camera path headless, saves frames
MOQ_TRACE_PATH=/path/to/transforms.json ./target/release/client -c subscribe \
  --namespace mymoqtail --delivery-mode subgroup --no-cert-validation \
  --request-policy vd_lod --duration 60 --save-frame-dir out/run1
```

Add `--window` to watch live instead (needs a display). The client stops at the end of the camera path.

**Where the decisions are made.** The client decides everything: every 500 ms it predicts the next viewports, ranks every (tile, layer), and subscribes to the best ones within its byte budget, sending a priority with each request. The relay sends the most urgent streams first. The server only decides the send order among tracks it was asked for (`--send-policy`).

`--request-policy` (client) and `--send-policy` (server) take the values of `RequestPolicyKind` (`apps/client/src/cli.rs`) and `SendPolicyKind` (`apps/origin-edge/src/cli.rs`); the doc comment of each value says what it does. The server's policy only orders the tracks it was asked for.

**Outputs** in `--save-frame-dir`: `raw/frame_XXXX.png` (one per rendered frame; frames can be skipped when the renderer falls behind), `download_log.csv` (per track: subscribe round trip, time to first byte, download and decode time, bytes), `render_log.csv` (per frame: render time, GPU uploads). Make a video with the section below.

Rendering flags `--fps`, `--width`, `--height`: see `--help`. `--max-points` reserves GPU memory for Gaussians, about 470 B each (50 M uses about 22 GiB): lower it if the scene renders black or stale frames on a 24 GB GPU.

Known limit: the client's bandwidth estimate divides bytes by decode time, not transfer time, so it reads 10–40 Gbps on localhost and the byte budget never limits a request.

## CLI usage

```bash
cargo run --release --bin client -- --command <COMMAND> [OPTIONS]
```

Every flag, its allowed values and its default: `client --help` (the values are enums in `apps/client/src/cli.rs`; `-c` is `Command`). `apps/client/README.md` has the MOQT protocol test scenarios (priority scheduling, joining FETCH, forward state). Two things `--help` cannot say: `--window` needs a display; `-c publish-namespace` in `client` sends synthetic data, use `origin-edge` as the server.

### Examples

Subscribe headlessly and save decoded frames to disk:

```bash
cargo run --release --bin client -- \
-c subscribe \
--namespace mymoqtail \
--delivery-mode subgroup \
--duration 30 \
--save-frame-dir ../output-subscribing
```

Subscribe with a live playback window instead:

```bash
cargo run --release --bin client -- \
-c subscribe \
--namespace mymoqtail \
--delivery-mode subgroup \
--duration 30 \
--window
```

Connect to a remote relay over raw QUIC:

```bash
cargo run --release --bin client -- \
-c subscribe \
--namespace mymoqtail \
--server moqt://10.0.0.1:4433 \
--delivery-mode subgroup \
--duration 30 \
--save-frame-dir ../output-test-network
```

## One guard, multiple fetching clients

Each `subscribe` network worker can pull a tile/layer's data either by holding a live SUBSCRIBE (the default) or by issuing a one-shot standalone FETCH for the latest object (`--use-fetch`). FETCH is what lets a viewport-adaptive viewer cheaply grab just the tile/layer it currently wants each decision window, without holding a persistent per-track SUBSCRIBE for every tile in the scene. The catch is that FETCH only returns data the relay already has cached — nothing keeps a track "hot" on its own.

That's what `--is-guard` is for: a guard client subscribes to **every** track described in the scene metadata and never lets go of any of them, continuously draining their streams for the lifetime of the run. It does no rendering itself; its only job is to keep every tile/layer subscribed so the relay (and the upstream `publish-namespace`) keeps producing and caching fresh objects for the whole scene. Any number of separate fetching clients can then run against the same namespace, each independently deciding which tiles/layers to FETCH based on its own viewport and network predictions.

**Terminal 1 — publish the namespace (relay already running, see above):**

```bash
MOQ_DATASET_DIR=/path/to/scene ./target/release/origin-edge -c publish-namespace --namespace mymoqtail --no-cert-validation
```

Run the relay with `--cache-expiration-minutes 30`: with the default 1 minute, tracks can expire before a fetching client asks. Start fetching clients only after the guard has received every track; FETCH returns only what the relay holds at that moment.

**Terminal 2 — guard (subscribes to every track, keeps the relay's cache warm, renders nothing):**

```bash
cargo run --release --bin client -- \
-c subscribe \
--namespace mymoqtail \
--delivery-mode subgroup \
--duration 30 \
--is-guard \         
--save-frame-dir ../output-guard
```

**Terminal 3+ — one or more fetching clients (real viewers, FETCH-only, independent viewports):**

```bash
cargo run --release --bin client -- \
-c subscribe \
--namespace mymoqtail \
--delivery-mode subgroup \
--duration 30 \
--use-fetch \
--window
```

```bash
cargo run --release --bin client -- \
-c subscribe \
--namespace mymoqtail \
--delivery-mode subgroup \
--duration 30 \
--use-fetch \
--save-frame-dir ../output-fetching-0
```

Start the guard before any fetching client — if no track has ever been subscribed to, the relay has nothing cached yet for FETCH to return. The guard is meant to be long-running and outlives individual viewers; fetching clients can join and leave freely since they hold no persistent subscriptions of their own.

## Turning dumped frames into a video

Once frames have been dumped with `--save-frame-dir`, encode them with `ffmpeg`:

```bash
ffmpeg -framerate 60 \
  -i /path/to/output/frame_%04d.png \
  -c:v libx264 -pix_fmt yuv420p \
  /path/to/output/output.mp4
```

If a subscribe run dropped frames (e.g. under bandwidth pressure), [raw2playback.py](raw2playback.py) fills the gaps by repeating the last successfully rendered frame (or a black frame, before the first one arrives) so the frame sequence is contiguous before encoding. Edit the paths at the top of the script for your run before using it.

## Testing under emulated network conditions

For adaptive-streaming experiments, the client can be run inside a Linux network namespace with `tc`/`netem` shaping applied to the veth pair, so you can measure behavior under a controlled bandwidth cap, delay, and loss.

**Run the client inside a namespace:**

```bash
sudo ip netns exec ns_client ./target/release/client \
-c subscribe \
--namespace mymoqtail \
--server moqt://10.0.0.1:4433 \
--delivery-mode subgroup \
--duration 30 \
--save-frame-dir ../output-test-network
```

**Baseline (no shaping) — bandwidth, delay, loss:**

```
--> Bandwidth (TCP)
- - - - - - - - - - - - - - - - - - - - - - - - -
[ ID] Interval           Transfer     Bitrate         Retr
[  5]   0.00-10.00  sec  39.4 GBytes  33.8 Gbits/sec    0             sender
[  5]   0.00-10.04  sec  39.4 GBytes  33.7 Gbits/sec                  receiver

--> Delay
--- 10.0.0.1 ping statistics ---
10 packets transmitted, 10 received, 0% packet loss, time 9234ms
rtt min/avg/max/mdev = 0.019/0.027/0.038/0.006 ms

--> Loss
- - - - - - - - - - - - - - - - - - - - - - - - -
[ ID] Interval           Transfer     Bitrate         Jitter    Lost/Total Datagrams
[  5]   0.00-10.00  sec  59.6 MBytes  50.0 Mbits/sec  0.000 ms  0/43160 (0%)  sender
[  5]   0.00-10.04  sec  59.6 MBytes  49.8 Mbits/sec  0.006 ms  0/43160 (0%)  receiver
```

**Add a 50 Mbit/s bandwidth cap:**

```bash
sudo ip netns exec ns_client tc qdisc add dev veth-client root tbf rate 50mbit burst 1mbit latency 50ms
sudo ip netns exec ns_client iperf3 -c 10.0.0.1
```

```
- - - - - - - - - - - - - - - - - - - - - - - - -
[ ID] Interval           Transfer     Bitrate         Retr
[  5]   0.00-10.00  sec  59.2 MBytes  49.6 Mbits/sec    0             sender
[  5]   0.00-10.06  sec  57.2 MBytes  47.7 Mbits/sec                  receiver
```

**Add delay (30ms ± 10ms), on top of the bandwidth cap:**

```bash
sudo ip netns exec ns_client tc qdisc del dev veth-client root
sudo ip netns exec ns_client tc qdisc add dev veth-client root handle 1: netem delay 30ms 10ms
sudo ip netns exec ns_client tc qdisc add dev veth-client parent 1: handle 2: tbf rate 50mbit burst 1mbit latency 50ms
sudo ip netns exec ns_client ping -c 10 10.0.0.1
```

```
--- 10.0.0.1 ping statistics ---
10 packets transmitted, 10 received, 0% packet loss, time 9012ms
rtt min/avg/max/mdev = 21.606/29.275/34.740/4.098 ms
```

**Add 0.5% loss, on top of delay and the bandwidth cap:**

```bash
sudo ip netns exec ns_client tc qdisc del dev veth-client root
sudo ip netns exec ns_client tc qdisc add dev veth-client root handle 1: netem delay 30ms 10ms loss 0.5%
sudo ip netns exec ns_client tc qdisc add dev veth-client parent 1: handle 2: tbf rate 50mbit burst 1mbit latency 50ms
sudo ip netns exec ns_client iperf3 -c 10.0.0.1 -u -b 50M
```

```
- - - - - - - - - - - - - - - - - - - - - - - - -
[ ID] Interval           Transfer     Bitrate         Jitter    Lost/Total Datagrams
[  5]   0.00-10.00  sec  59.6 MBytes  50.0 Mbits/sec  0.000 ms  0/43160 (0%)  sender
[  5]   0.00-10.14  sec  58.4 MBytes  48.4 Mbits/sec  4.018 ms  848/43160 (2%)  receiver
```

**Clean up the network shaping:**

```bash
sudo ip netns exec ns_client tc qdisc del dev veth-client root
sudo tc qdisc del dev veth-host root
```

Check that it worked — both should show `qdisc noqueue`:

```bash
sudo ip netns exec ns_client tc qdisc show dev veth-client
sudo tc qdisc show dev veth-host
```

## Run our experiments without building

On the machine where our pinned binaries and datasets live (mario), see section A of `/mnt/data1/samk/gs-quic/GS-MOQT/.claude/docs/SETUP.md` (the GS-MOQT harness, above); section B sets up a new machine.

## Further reading

- [apps/client/README.md](apps/client/README.md) — full CLI reference and MOQT protocol testing scenarios (priority scheduling, joining FETCH, forward state, etc.)
- [apps/client/ARCHITECTURE.md](apps/client/ARCHITECTURE.md) — pipeline architecture and extension points (schedulers, viewport/network predictors, renderer backends, decoders) *(in Chinese)*
- [libs/lmg-format/README.md](libs/lmg-format/README.md) — the LMG scene format used by the LMG renderer backend
