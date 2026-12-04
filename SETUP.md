# Setup

**Keep this file fresh: update it in the same change as the code or what a machine needs.** One clone of this repo runs everything: the relay, the server (publisher, or sender plus Gaussian selector), the viewers, the launcher, the checks and the scorer (`testbed/README.md`). Nothing is read from another repo or another user's folders once the steps below are done. Written on mario (Ubuntu 24.04, 4x RTX 3090, sm_86); `<you>` is your user name, `W=/mnt/data1/<you>` your work folder (keep `/` free: tools and caches go under `W` too, not your home).

## 1. What the machine needs (root, once per machine)

Check each; on mario all are there.

- NVIDIA driver, `g++-12`, CUDA 12.0 `nvcc` on the PATH (the client's rasterizers: `nvcc --version`; nvcc 12.0 rejects g++-13), CUDA 11.7 in `/usr/local/cuda-11.7` (the scorer's kernels and the Python rasterizers), `git`, `curl`, `openssl`, `ffmpeg`, `/usr/local/bin/vmaf` (VMAF scoring only), `systemd` user services.
- UDP receive buffer: relay, server and client refuse to start below 7.5 MB. Check `sysctl net.core.rmem_max` >= 7500000, else `sudo sysctl -w net.core.rmem_max=7500000` and `echo net.core.rmem_max=7500000 | sudo tee /etc/sysctl.d/90-gsmoqt-udp.conf`.
- Link shaping by tc (only for runs with `network.shape: true`, the default; with `false` skip this): `sudo install -m 755 -o root -g root testbed/shaper/gsmoqt-shape /usr/local/sbin/`; per user a sudoers line for exactly that command, `echo '<you> ALL=(root) NOPASSWD: /usr/local/sbin/gsmoqt-shape *' | sudo tee /etc/sudoers.d/gsmoqt-shape-<you> && sudo chmod 440 /etc/sudoers.d/gsmoqt-shape-<you>`; and the shared lock every user's shaper calls take, root-owned and writable by all: `echo 'f /tmp/gsmoqt-shape.lock 0666 root root -' | sudo tee /etc/tmpfiles.d/gsmoqt-shape.conf && sudo systemd-tmpfiles --create /etc/tmpfiles.d/gsmoqt-shape.conf`. Check as the user: `sudo -n /usr/local/sbin/gsmoqt-shape show` and `stat -c '%U %a' /tmp/gsmoqt-shape.lock` (`root 666`).

## 2. Your tools (as you, once)

```bash
W=/mnt/data1/<you>
cat >> ~/.bashrc <<EOF
export W=$W RUSTUP_HOME=$W/.tools/rustup CARGO_HOME=$W/.tools/cargo PATH=$W/.tools/cargo/bin:\$PATH
export CONDA_PKGS_DIRS=$W/.tools/conda_pkgs PIP_CACHE_DIR=$W/.tools/pip_cache XDG_CACHE_HOME=$W/.cache
EOF
source ~/.bashrc
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --default-toolchain 1.96.0
loginctl enable-linger   # your detached jobs keep running after you log out (no root needed)
```

Conda: any install of yours (`conda --version`); the environments below go under `W`, not into it.

## 3. The repo

```bash
cd $W && git clone git@github.com:SYJINTW/moqtail-client.git && cd moqtail-client
# not yet a collaborator of the private GitHub repo: clone a copy on the same machine instead, and switch later
#   git clone --no-hardlinks -b main /mnt/data1/samk/gs-quic/GS-MOQT/moqtail-client && cd moqtail-client
#   git remote set-url origin git@github.com:SYJINTW/moqtail-client.git
git checkout -b <your branch>
cd apps/relay/cert && openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 3650 \
  -subj /CN=localhost -addext "subjectAltName=DNS:localhost,IP:127.0.0.1" -keyout key.pem -out cert.pem && cd ../../..
CXX=g++-12 cargo build --release --bin client --bin origin-edge --bin relay
```

The certificate is gitignored and self-signed (viewers pass `--no-cert-validation`). For a GPU other than sm_86 change the `-arch=sm_86` flags in `apps/client/build.rs`. Draco-coded datasets only: `README.md` (Draco) and `--features client/draco`.

## 4. Python

Two environments: the selector's and scorer's (Python 3.7, PyTorch 1.12 with CUDA, and three CUDA packages built from `testbed/third_party/`), and a recent Python for the launcher, the checks and VMAF.

```bash
conda env create -p $W/envs/gsmoq -f testbed/environment.yml
for r in diff-gaussian-rasterization-lapisgs diff-gaussian-rasterization simple-knn; do \
  CUDA_HOME=/usr/local/cuda-11.7 TORCH_CUDA_ARCH_LIST=8.6 $W/envs/gsmoq/bin/pip install --no-build-isolation \
  ./testbed/third_party/LapisGS-object-based-renderer/submodules/$r; done
conda create -y -p $W/envs/gsmoq-tools python=3.11 pyyaml pandas numpy scipy matplotlib
```

Then point the config at your environment, check that the selector starts, and commit the config on your branch:

```bash
sed -i "s#^  python: .*#  python: $W/envs/gsmoq/bin/python#" testbed/config/gsmoqt.yaml
$W/envs/gsmoq/bin/python testbed/edge/scheduler.py --help > /dev/null && echo selector ok
git commit -am "machine.python: my environment"
```

## 5. Data

Inputs live in `testbed/data/` (gitignored). Copy what you run from a machine that has the datasets; the copy is self-contained (no link back, paths inside rewritten), so later changes there do not reach you. On mario, Campus for ours and VCUTS (41 GB; 10 to 60 minutes, depending on what else reads the disk):

```bash
$W/envs/gsmoq-tools/bin/python testbed/edge/copy_data.py /mnt/data1/samk/gs-quic/GS-MOQT/data testbed/data \
  --scenes campus --methods single_order vcuts
```

`--methods` takes the names of `testbed/edge/methods.py`; more scenes or methods later add only what is missing. It ends by listing dangling links it skipped (none needed by a run).

## 6. A first run

An experiment is a folder whose `scripts/config.yaml` is a copy of `testbed/config/gsmoqt.yaml` plus an `experiment:` section (its keys: the comment at the end of `gsmoqt.yaml`); the folder alone says what ran. Every switch (perfect pose, perfect bandwidth, tc, codec, buffer, ...) is a key: `testbed/README.md` "Switches".

```bash
E=$W/experiments/$(date +%F)_campus_first; mkdir -p $E/scripts
cp testbed/config/gsmoqt.yaml $E/scripts/config.yaml
cat >> $E/scripts/config.yaml <<'EOF'
experiment:
  server_ranked_alone: true
  scenes: [campus]
  systems: [single_order, vcuts]
  gpus: [<a free GPU>]
  viewers: 1
  paths: 1
  sanity_paths: 1
  caps_mbps: [120]
  trace_set: {default: spline200_90s}
  checks: [priority]
  phases:
    - groups: [{lanes: 1, slot0: <your port slot>}]
EOF
```

Then open `$E/scripts/config.yaml` and replace the two `<...>`:

- `<a free GPU>`: a GPU nobody uses: `nvidia-smi`, or `python3 testbed/edge/gpu_free.py <gpu>` (prints who uses it, or nothing if free).
- `<your port slot>`: slot `k` uses relay ports from 4433 + 100 k; two runs on one slot collide. On mario slots 0-9 are samk's; take 10 and up, a different one for each run that streams at the same time.
- Without the root steps of section 1 (tc shaping): in the same file, under `network:`, set `shape: false`.

Start it detached, as a systemd user service, so it keeps running if you log out (the service gets no login environment, so the Rust and Python paths are passed). It takes about 25 minutes: the first part builds and copies the binaries into `$E/bin`, then each method streams 60 s plus its start-up.

```bash
systemd-run --user --unit=campus_first -p MemoryMax=60G -E RUSTUP_HOME=$RUSTUP_HOME -E CARGO_HOME=$CARGO_HOME \
  -E PATH=$W/envs/gsmoq-tools/bin:$W/.tools/cargo/bin:/usr/local/bin:/usr/bin:/bin \
  $W/envs/gsmoq-tools/bin/python $PWD/testbed/edge/run_experiment.py $E --sanity
tail -f $E/logs/status.log     # progress; Ctrl-C stops only the tail
```

It is done when the log says `streaming done: 2 of 2 runs, 2 passed`. `--sanity` streams the first camera path of each job; a run counts only if its checks pass (`PASSED` in the run folder, details in `priority_check.json`). Runs: `$E/runs/<scene>/<cap>mbps/<method>/path<p>/` (one viewer folder each, the server's logs in `server/`). Stop a run: `systemctl --user stop campus_first`.

Scoring (PSNR, SSIM, LPIPS, VMAF against the full scene): `$W/envs/gsmoq-tools/bin/python testbed/edge/score_runs.py $E/runs --gpus <gpu> --logs $E/logs`.

## Errors seen

- `#error -- unsupported GNU version!`: nvcc with g++-13; build with `CXX=g++-12`.
- A program exits at start about the UDP receive buffer: `net.core.rmem_max` (section 1).
- `sudo: a password is required`, or `flock: ... Permission denied` on `/tmp/gsmoqt-shape.lock`: section 1's shaping steps, or run with `network.shape: false`.
- `priority FAILED ... No module named 'pandas'`: the launcher ran with a Python without pandas; start it with the tools Python as above.
- All-black frames, no error: the viewer shared a GPU with another CUDA job; give it a free one.
