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