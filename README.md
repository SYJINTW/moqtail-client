# MOQtail for Volumetric Video

### None GUI Version
```
cargo run --release --bin client -- \
-c subscribe \
--namespace mymoqtail \
--delivery-mode subgroup \
--duration 30 --save-frame-dir ../output-lmg
```

### GUI Version
```
cargo run --release --bin client -- \
-c subscribe \
--namespace mymoqtail \
--delivery-mode subgroup \
--duration 30 --window
```

## Playback to .mp4 file
ffmpeg -framerate 60 \
-i /home/syjintw/Desktop/vvs/output-3dgs/playback/frame_%04d.png \
-c:v libx264 -pix_fmt yuv420p \
/home/syjintw/Desktop/vvs/output-3dgs/output.mp4

cargo build --release --bin client

sudo ip netns exec ns_client ./target/release/client \
  -c subscribe \
  --namespace mymoqtail \
  --server moqt://10.0.0.1:4433 \
  --delivery-mode subgroup \
  --duration 30 \
  --save-frame-dir ../output-test-network


### Without any limitation
**Results** 
 
--> Bandwidth (TCP)
```bash
- - - - - - - - - - - - - - - - - - - - - - - - -
[ ID] Interval           Transfer     Bitrate         Retr
[  5]   0.00-10.00  sec  39.4 GBytes  33.8 Gbits/sec    0             sender
[  5]   0.00-10.04  sec  39.4 GBytes  33.7 Gbits/sec                  receiver
```

--> Delay
```bash
--- 10.0.0.1 ping statistics ---
10 packets transmitted, 10 received, 0% packet loss, time 9234ms
rtt min/avg/max/mdev = 0.019/0.027/0.038/0.006 ms
```

--> Loss
```bash
- - - - - - - - - - - - - - - - - - - - - - - - -
[ ID] Interval           Transfer     Bitrate         Jitter    Lost/Total Datagrams
[  5]   0.00-10.00  sec  59.6 MBytes  50.0 Mbits/sec  0.000 ms  0/43160 (0%)  sender
[  5]   0.00-10.04  sec  59.6 MBytes  49.8 Mbits/sec  0.006 ms  0/43160 (0%)  receiver
```


### Add bandwidth limitation
**Setup**
```bash
sudo ip netns exec ns_client tc qdisc add dev veth-client root tbf rate 50mbit burst 1mbit latency 50ms
```
**Check bandwidth results**
```bash
sudo ip netns exec ns_client iperf3 -c 10.0.0.1
```
--> Results
```bash
- - - - - - - - - - - - - - - - - - - - - - - - -
[ ID] Interval           Transfer     Bitrate         Retr
[  5]   0.00-10.00  sec  59.2 MBytes  49.6 Mbits/sec    0             sender
[  5]   0.00-10.06  sec  57.2 MBytes  47.7 Mbits/sec                  receiver
```

### Add delay (30ms±10ms)
**Setup**
```bash
sudo ip netns exec ns_client tc qdisc del dev veth-client root
sudo ip netns exec ns_client tc qdisc add dev veth-client root handle 1: netem delay 30ms 10ms
sudo ip netns exec ns_client tc qdisc add dev veth-client parent 1: handle 2: tbf rate 50mbit burst 1mbit latency 50ms
```
**Check delay results**
```bash
sudo ip netns exec ns_client ping -c 10 10.0.0.1
```
--> Results
```bash
--- 10.0.0.1 ping statistics ---
10 packets transmitted, 10 received, 0% packet loss, time 9012ms
rtt min/avg/max/mdev = 21.606/29.275/34.740/4.098 ms
```

### Add loss (loss 0.5%)
**Setup**
```bash
sudo ip netns exec ns_client tc qdisc del dev veth-client root
sudo ip netns exec ns_client tc qdisc add dev veth-client root handle 1: netem delay 30ms 10ms loss 0.5%
sudo ip netns exec ns_client tc qdisc add dev veth-client parent 1: handle 2: tbf rate 50mbit burst 1mbit latency 50ms
```
**Check loss results**
```bash
sudo ip netns exec ns_client iperf3 -c 10.0.0.1 -u -b 50M
```
--> Results
```bash
- - - - - - - - - - - - - - - - - - - - - - - - -
[ ID] Interval           Transfer     Bitrate         Jitter    Lost/Total Datagrams
[  5]   0.00-10.00  sec  59.6 MBytes  50.0 Mbits/sec  0.000 ms  0/43160 (0%)  sender
[  5]   0.00-10.14  sec  58.4 MBytes  48.4 Mbits/sec  4.018 ms  848/43160 (2%)  receiver
```

### Clean network settings
**Cleaning**
```bash
sudo ip netns exec ns_client tc qdisc del dev veth-client root
sudo tc qdisc del dev veth-host root
```

**Checking**
```bash
sudo ip netns exec ns_client tc qdisc show dev veth-client
sudo tc qdisc show dev veth-host
```
--> Should show like below
```bash
qdisc noqueue 0: root refcnt 2 
qdisc noqueue 0: root refcnt 2 
```