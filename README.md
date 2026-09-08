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