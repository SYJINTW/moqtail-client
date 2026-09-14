# moqtail-client 架構說明

這份文件給任何要在這個 client 上做研究(新的 scheduler、新的 predictor、新的
renderer backend)的人看。目標是讓你不用讀完整份 `subscriber.rs` 就知道要改
哪裡。

## 核心原則：兩類程式碼

這個 client 分成兩類，物理上（之後）分在不同資料夾：

1. **Core pipeline**：network dispatcher、下載狀態追蹤、LMG
   dependency gating、render loop 的執行緒管理。**你不需要、也不應該修改
   這些**，除非你確定自己在改的正是這一層。這裡的 bug 很難查，因為牽涉到
   多個 thread/task 之間的時序。
2. **Extension points**：以 trait 定義的介面，你只要寫一個新的
   實作、在 `run()` 裡換一行建構子，就能接上整個系統。目前有：
   - `ViewportPredictor`（`viewport_predictor.rs`）
   - `NetworkPredictor`（`network_predictor.rs`）
   - Scheduler 本體（`scheduler.rs`，`async fn xxx_scheduler(...)`)
   - `RendererBackend`（渲染後端，`subscriber.rs` 裡，之後會搬到 `render/`）
   - `Decoder`（解壓縮，`decoders.rs`）

**如果你只是要測試一個新的 scheduling 演算法或 predictor，你應該只需要
碰第 2 類的檔案。** 如果你發現自己在改 `spawn_stream_dispatcher`、
`send_or_defer`、`TileRegistry`，先停下來想一下是不是真的需要改這裡——
多數研究需求（不同的下載決策、不同的視角預測）不需要碰這一層。

## 整體資料流
1. **Render Thread**（std::thread，跑 `renderer.render()`）
   - 每渲染一幀，送一筆 `ViewportSample`（position + rotation + timestamp）
     給 Scheduler，透過 `tx_trace`/`rx_trace`
   - 從 `rx_data`（`mpsc::channel<SceneChunk>`）收 Network Worker 解析好的
     場景資料，上傳 GPU

2. **Scheduler**（tokio task，`scheduler.rs`）
   - 收 `ViewportSample`（來自 Render Thread）、`NetworkSample`（來自
     Network Worker，透過 `tx_netstat`/`rx_netstat`）
   - 每個決策視窗：
     1. `ViewportPredictor.predict_trajectory()` 預測未來一段軌跡
     2. `NetworkPredictor.predict()` 預測目前頻寬
     3. `visibility.rs` 判斷每個 tile 在軌跡中是否可見
     4. 依「可見 > base layer > 距離近」排序，在頻寬預算內選出要訂閱的 track
   - 送 `NetworkCommand::Subscribe`/`Drop` 給 Network Engine，透過
     `tx_req`/`rx_req`

3. **Network Engine**（`run()` 裡的 `while let Some(command) = rx_req.recv().await`）
   - 收到 `NetworkCommand::Subscribe`，為每個 track `tokio::spawn` 一個
     Network Worker

4. **Network Worker**（每個 track 一個 tokio task）
   - 呼叫 `subscribe_track()` 送出 SUBSCRIBE，拿到 `track_alias`
   - 呼叫 `register_route()` 向 Stream Dispatcher 註冊這個 `track_alias`
     的接收管道
   - 等待 Dispatcher 把屬於自己的 payload 送過來
   - 解碼、解析、透過 `TileRegistry`/`send_or_defer` 處理 LMG dependency
     gating，送出 `SceneChunk` 給 Render Thread（`tx_data`）
   - 送 `NetworkSample`（throughput/RTT）給 Scheduler（`tx_netstat`）

5. **Stream Dispatcher**（唯一呼叫 `accept_uni()` 的地方）
   - 持續 `accept_uni()` 收 stream，讀出完整 payload
   - 依 object 帶的 `track_alias` 查 `StreamRoutes`（`track_alias ->
     channel` 的表），把 payload 轉交給對應的 Network Worker


## 每條 channel 的用途

| Channel | 型別 | 誰送 | 誰收 | 用途 |
|---|---|---|---|---|
| `tx_trace`/`rx_trace` | `ViewportSample` | Render Thread | Scheduler | 每渲染一幀送一次目前的相機位置+朝向 |
| `tx_netstat`/`rx_netstat` | `NetworkSample` | Network Worker | Scheduler | 每個 track 下載完送一次即時頻寬/RTT |
| `tx_req`/`rx_req` | `NetworkCommand` | Scheduler | Network Engine | Scheduler 決定要訂閱/丟棄哪個 track |
| `tx_data`/`rx_data` | `SceneChunk` | Network Worker (經 TileRegistry) | Render Thread | 解析完成、可以上傳 GPU 的場景資料 |
| `tx_log`/`rx_log` | `DownloadLogEntry` | Network Worker | Log Thread (寫 CSV) | 下載效能數據，不影響決策 |
| `tx_render_log`/`rx_render_log` | `RenderLogEntry` | Render Thread | Render Log Thread (寫 CSV) | 渲染效能數據 |
| `DownloadStatusMap` (不是 channel，是共享的 `Arc<TokioMutex<HashMap<...>>>`) | `LayerStatus` | Network Worker 寫 | Scheduler 讀 | 每個 (tile_id, layer_id) 目前處在哪個下載階段 |
| `StreamRoutes` (共享狀態) | `HashMap<track_alias, Sender<Vec<u8>>>` | Dispatcher 讀，Worker 寫 | — | dispatcher 依 track_alias 把收完的 payload 轉交給對的 worker |

## 為什麼需要 Stream Dispatcher

MOQT 的 `accept_uni()` 語意是「這條 connection 上下一個被打開的 uni-stream，
不管是誰的」。如果每個 track 的下載 worker 各自呼叫 `accept_uni()`，多個
worker 同時在下載時會互搶對方的 stream，導致資料被拿錯人讀走、丟棄，你
會看到大量「資料通道關閉」但沒有「下載成功」的 log。

修法：整條 connection **只有一個地方**呼叫 `accept_uni()`
(`spawn_stream_dispatcher`)。它讀出每個 stream 的完整 payload，看
object 帶的 `track_alias`，查 `StreamRoutes` 這張表，把 payload 轉交給
註冊了這個 alias 的 worker。Worker 端呼叫 `register_route()` 拿到一個
`Receiver`，`.recv().await` 等待自己的資料到齊。

**這是管線骨幹，不要修改，除非你要改的是傳輸層本身。**

## 冷啟動問題

`viewport_aware_scheduler` 完全依賴 viewport 預測才能決策，但第一筆
`ViewportSample` 要等 render thread 先渲染出一幀才會送出，而 render
thread 又卡在等第一份 `SceneChunk` —— 形成死結。所以每個 scheduler 開頭
都需要一段「冷啟動」：無條件訂閱一批初始 track（通常是所有 tile 的 base
layer），讓 render thread 能拿到初始資料、跑起來、送出第一筆 viewport，
才能解開這個死結。**寫新 scheduler 時記得處理這一步**，可以照抄
`viewport_aware_scheduler` 開頭那段。

## 如何新增一個 ViewportPredictor

1. 在 `viewport_predictor.rs` 裡實作 `ViewportPredictor` trait：
```rust
   pub struct MyPredictor { /* 你的參數 */ }
   impl ViewportPredictor for MyPredictor {
       fn predict_trajectory(
           &self,
           history: &[ViewportSample],
           horizon_ms: f64,
           step_ms: f64,
       ) -> Vec<ViewportSample> {
           // 你的邏輯
       }
   }
```
2. 在 `run()` 裡把
   `Box::new(crate::viewport_predictor::LinearExtrapolationPredictor::default())`
   換成 `Box::new(MyPredictor { ... })`。
3. 不需要碰任何其他檔案。

## 如何新增一個 NetworkPredictor

跟上面一樣，實作 `network_predictor.rs` 裡的 `NetworkPredictor` trait，
換掉 `run()` 裡對應的那一行建構子。

## 如何新增一個 Scheduler

1. 在 `scheduler.rs` 加一個新的 `pub async fn my_scheduler(...)`，簽名照抄
   `viewport_aware_scheduler` 或其他既有 scheduler。
2. **記得處理冷啟動**（見上面「冷啟動問題」）。
3. 在 `run()` 裡換掉呼叫的那一行。
4. 不需要碰 `pipeline/` 底下任何東西（dispatcher、TileRegistry、
   network worker）。

## 已知限制 / 之後要做的事

- FETCH 路徑（`config.use_fetch = true`）還沒接上 dispatcher，多個 track
  同時走 FETCH 會有跟 SUBSCRIBE 路徑修好之前一樣的 race condition。
- `t_first_byte`（TTFB）在 dispatcher 化之後精準度下降，目前用「收完整份
  payload」的時間頂替，不是真正的「第一個 byte 到達」時間。
- Scheduler 切換目前還是用註解手動切換 + 重新編譯，之後應該改成 CLI 參數。

## 新目錄結構
```bash
apps/client/src/
├── pipeline/
│   ├── mod.rs
│   ├── types.rs
│   ├── dispatcher.rs
│   ├── tile_registry.rs
│   ├── scene_chunk.rs
│   └── network_worker.rs
├── render/
│   ├── mod.rs
│   ├── renderer_backend.rs
│   └── camera_trace.rs
├── scheduler.rs          (不動)
├── viewport_predictor.rs (不動)
├── network_predictor.rs  (不動)
├── visibility.rs         (不動)
├── camera_math.rs        (不動)
├── decoders.rs           (不動，假設已存在)
└── subscriber.rs         (大幅縮減，只剩 run() 的骨架)
```