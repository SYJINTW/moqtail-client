# MOQtail Client — Volumetric Video Streaming

This repository is a fork of [MOQtail](https://github.com/moqtail/moqtail) that extends the Rust reference client (`apps/client`) into a research testbed for streaming **volumetric video** (3D Gaussian Splatting, LMG, and mesh-based scenes) over [MoQ Transport](https://datatracker.ietf.org/doc/draft-ietf-moq-transport/) (MOQT). It adds a viewport- and network-aware adaptive streaming pipeline, GPU rendering backends, and tooling for capturing and evaluating playback, on top of the upstream MOQtail protocol library and relay.

This README only covers the **client** app. For the underlying protocol library, relay, and TypeScript client, see [README.old.md](README.old.md).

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
- The vendored submodules under `apps/client/submodules/` (`diff-gaussian-rasterization`, `diff-gaussian-rasterization-lapisgs`, `diff-gaussian-rasterization-lmg`, `Draco-for-3DGS`) must be checked out and, for Draco, built (a `libdraco.a` in `Draco-for-3DGS/build_dir`) before compiling the client
- `ffmpeg`, if you want to turn dumped frames into a video

> The CUDA build flags in `build.rs` default to `-arch=sm_86` (RTX 30-series). If you have a different GPU generation, edit that flag to match your architecture (e.g. `sm_75` for RTX 20-series, `sm_89` for RTX 40-series) before building.

## Building

```bash
cargo build --release --bin client
```

This builds the `client` binary at `target/release/client`, along with its workspace dependencies (`libs/moqtail-rs`, `libs/lmg-format`, `libs/spatial-math`).

## Running a relay

The client needs a MOQtail relay to talk to. From the workspace root:

```bash
cargo run -p relay -- --port 4433 --cert-file apps/relay/cert/cert.pem --key-file apps/relay/cert/key.pem
```

See [apps/relay/cert/README.md](apps/relay/cert/README.md) for generating local certificates, and [README.old.md](README.old.md) for the relay's Docker image.

## CLI usage

```bash
cargo run --release --bin client -- --command <COMMAND> [OPTIONS]
```

| Command             | Description                                        |
| ------------------- | --------------------------------------------------- |
| `publish`           | Publish objects to a track                         |
| `publish-namespace` | Publish a namespace and auto-respond to subscribes |
| `subscribe`         | Subscribe to a track and receive/render objects    |
| `subscribe-tracks`  | Subscribe to all tracks under a namespace prefix   |
| `fetch`             | Fetch specific object ranges from a track          |

Common options (see [apps/client/README.md](apps/client/README.md) for the full reference, including publish/fetch-only flags):

| Option                  | Short | Default                 | Description                                       |
| ------------------------ | ----- | ----------------------- | -------------------------------------------------- |
| `--command`              | `-c`  | _(required)_             | Command to run                                     |
| `--server`               | `-s`  | `moqt://127.0.0.1:4433` | Server address as a `moqt://` URI                  |
| `--transport`            |       | `web-transport`         | Session transport (`web-transport` or `quic`)      |
| `--namespace`            | `-n`  | `moqtail`               | Track namespace                                    |
| `--delivery-mode`        |       | `subgroup`              | Object delivery mode (`subgroup` or `datagram`)    |
| `--duration`             | `-d`  | `0`                     | Subscribe duration in seconds (`0` = indefinite)   |
| `--no-cert-validation`   |       | `false`                 | Skip certificate validation (self-signed certs)    |

Volumetric-video-specific options added in this fork (subscribe only):

| Option              | Default    | Description                                                        |
| ------------------- | ---------- | -------------------------------------------------------------------- |
| `--window`           | `false`    | Open a live playback window instead of (or in addition to) dumping frames |
| `--save-frame-dir`   | `./output` | Directory to save decoded frames as PNG files                       |
| `--is-guard`         | `false`    | Enable guard mode, which keeps every subscribed track alive/heartbeating |
| `--use-fetch`        | `false`    | Use FETCH instead of SUBSCRIBE to retrieve track data                |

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

**Terminal 1 — publish the namespace:**

```bash
cargo run --release --bin client -- -c publish-namespace --namespace mymoqtail
```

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

## Further reading

- [apps/client/README.md](apps/client/README.md) — full CLI reference and MOQT protocol testing scenarios (priority scheduling, joining FETCH, forward state, etc.)
- [apps/client/ARCHITECTURE.md](apps/client/ARCHITECTURE.md) — pipeline architecture and extension points (schedulers, viewport/network predictors, renderer backends, decoders) *(in Chinese)*
- [libs/lmg-format/README.md](libs/lmg-format/README.md) — the LMG scene format used by the LMG renderer backend
