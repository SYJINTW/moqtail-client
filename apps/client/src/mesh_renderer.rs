// Mesh 渲染後端：純 Rust + wgpu，不需要 CUDA。
//
// 與 3DGS / LapisGS 的 CUDA rasterizer 不同，Mesh 走的是傳統三角面片光柵化，
// 因此獨立成一個模組，由 subscriber.rs 依 Metadata 的 rasterizer.backend 決定要不要啟用。

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// 背景 (沒有任何三角面片覆蓋) 的線性深度值，對齊 Python 端的 bg_mask 慣例。
pub const BACKGROUND_DEPTH: f32 = -1.0;

/// 背景顏色。Python 那邊 mesh_renderer_nvdiffrast 的預設是白色 (1.0, 1.0, 1.0)，
/// 這裡跟 3DGS 後端一致用黑色；要換成白底只要改這一行。
const BACKGROUND_COLOR: [f32; 3] = [0.0, 0.0, 0.0];

/// 輸出貼圖用非 sRGB 的 Unorm。
///
/// 這點必須跟 Python 對齊：nvdiffrast 是把 dr.interpolate 出來的 0~1 頂點顏色
/// 原封不動存進 tensor，之後直接乘 255 落地。如果這裡用 Rgba8UnormSrgb，wgpu 會
/// 把 fragment shader 的輸出當成 linear 值再編碼成 sRGB，0.5 會變成 187 而不是
/// 128，整張圖偏亮、對比被壓掉，看起來就是顏色很淡。
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

// 頂點結構
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    color: [f32; 3],
}

const SHADER_SOURCE: &str = "
    struct CameraUniform { view_proj: mat4x4<f32> };
    @group(0) @binding(0) var<uniform> camera: CameraUniform;

    struct VertexInput {
        @location(0) position: vec3<f32>,
        @location(1) color: vec3<f32>,
    };
    struct VertexOutput {
        @builtin(position) clip_position: vec4<f32>,
        @location(0) color: vec3<f32>,
        @location(1) w_clip: f32,
    };

    @vertex
    fn vs_main(model: VertexInput) -> VertexOutput {
        var out: VertexOutput;
        out.clip_position = camera.view_proj * vec4<f32>(model.position, 1.0);
        // 修正 Y 軸方向以對齊 OpenCV/PyTorch 習慣
        out.clip_position.y = -out.clip_position.y;
        out.color = model.color;
        out.w_clip = out.clip_position.w; // 擷取 w_clip 當作線性深度
        return out;
    }

    // 定義雙輸出：同時畫 RGB 和深度
    struct FragmentOutput {
        @location(0) color: vec4<f32>,
        @location(1) linear_depth: f32,
    };

    @fragment
    fn fs_main(in: VertexOutput) -> FragmentOutput {
        var out: FragmentOutput;
        out.color = vec4<f32>(in.color, 1.0);
        out.linear_depth = in.w_clip;
        return out;
    }
";

pub struct MeshRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    // CPU 端保留已累積的整份網格，收到新 layer 時往上疊而不是覆蓋
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    vertex_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,

    // 離螢幕算圖用的 Texture 與讀回 CPU 用的 Buffer
    color_texture: wgpu::Texture,
    // 負責遮擋剔除的系統 Z-Buffer (只在 GPU 內部使用，不讀回 CPU)
    depth_texture: wgpu::Texture,
    // 存 w_clip 的貼圖，這才是我們要輸出的線性深度
    linear_depth_texture: wgpu::Texture,
    output_color_buffer: wgpu::Buffer,
    output_depth_buffer: wgpu::Buffer,

    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
}

impl MeshRenderer {
    pub async fn new(width: u32, height: u32) -> Result<Self, String> {
        // 1. 初始化 GPU 設備
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .ok_or_else(|| "找不到任何可用的 GPU adapter (wgpu)".to_string())?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await
            .map_err(|e| format!("無法建立 wgpu device: {e:?}"))?;

        // 2. 準備 Shader (WGSL 格式)
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Mesh Shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });

        // 3. 建立 Pipeline (開啟深度測試)
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Mesh Pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                }],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                targets: &[
                    // Target 0: RGB Color
                    Some(wgpu::ColorTargetState {
                        format: COLOR_FORMAT,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    // Target 1: Linear Depth (對應 out.linear_depth)
                    // R32Float 不支援 blending，必須給 None。
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None, // 暫時關閉背面剔除確保雙面可見
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        });

        // 4. 準備背景算圖用的 Texture 和讀取用的 Buffer
        let tex_desc = wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        };
        let color_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Color Texture"),
            ..tex_desc
        });

        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Depth Texture"),
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            ..tex_desc
        });

        let linear_depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Linear Depth Texture"),
            format: wgpu::TextureFormat::R32Float, // 單通道 32-bit float
            ..tex_desc
        });

        // 每行像素的 byte 數必須是 256 的倍數 (wgpu 的硬性規定)
        // RGBA8 與 R32Float 都剛好是 4 bytes/pixel，可以共用同一個 stride。
        let bytes_per_pixel = 4u32;
        let padded_bytes_per_row = (width * bytes_per_pixel + 255) & !255;

        let output_color_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Output Color Buffer"),
            size: (padded_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let output_depth_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Output Depth Buffer"),
            size: (padded_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            vertices: Vec::new(),
            indices: Vec::new(),
            vertex_buffer: None,
            index_buffer: None,
            color_texture,
            depth_texture,
            linear_depth_texture,
            output_color_buffer,
            output_depth_buffer,
            width,
            height,
            padded_bytes_per_row,
        })
    }

    /// 疊加一份網格資料。verts/colors 為每頂點 3 個 f32，faces 為每三角形 3 個索引。
    ///
    /// 語意跟 3DGS 的 update_gaussians_on_gpu 一致：收到 mesh_1 之後畫的是
    /// mesh_0 + mesh_1，而不是只畫 mesh_1。新進來的 face 索引是相對於自己那份
    /// 頂點清單的，所以要整體平移已累積的頂點數。
    pub fn add_mesh(&mut self, verts: &[f32], colors: &[f32], faces: &[i32]) {
        let base = self.vertices.len() as u32;
        let num_verts = verts.len() / 3;
        self.vertices.reserve(num_verts);
        for i in 0..num_verts {
            // 顏色可能缺漏 (例如沒有 red/green/blue 也沒有 f_dc)，缺的一律補灰色。
            let color = if colors.len() >= (i + 1) * 3 {
                [colors[i * 3], colors[i * 3 + 1], colors[i * 3 + 2]]
            } else {
                [0.7, 0.7, 0.7]
            };
            self.vertices.push(Vertex {
                position: [verts[i * 3], verts[i * 3 + 1], verts[i * 3 + 2]],
                color,
            });
        }

        // 把 i32 轉 u32 並平移到累積後的位置
        self.indices
            .extend(faces.iter().map(|&x| x as u32 + base));

        self.vertex_buffer = Some(self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("Vertex Buffer"),
                contents: bytemuck::cast_slice(&self.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            },
        ));
        self.index_buffer = Some(self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("Index Buffer"),
                contents: bytemuck::cast_slice(&self.indices),
                usage: wgpu::BufferUsages::INDEX,
            },
        ));
    }

    /// 目前已累積的 (頂點數, 三角面片數)
    pub fn mesh_stats(&self) -> (usize, usize) {
        (self.vertices.len(), self.indices.len() / 3)
    }

    /// 渲染一幀。`rgb_out` 長度需為 width*height*3，`depth_out` 若提供則需為 width*height。
    ///
    /// 這裡沒有任何 `.await`：wgpu 的 map_async 搭配 `device.poll(Maintain::Wait)`
    /// 本來就是同步等待，所以直接做成一般函式，讓 Render Thread 可以直接呼叫。
    pub fn render_into(
        &self,
        view_proj_matrix: &[f32; 16],
        rgb_out: &mut [u8],
        depth_out: Option<&mut [f32]>,
    ) {
        // 還沒收到任何面片時輸出純背景色，避免下游拿到空 buffer。
        if self.indices.is_empty() || self.vertex_buffer.is_none() {
            for (i, px) in rgb_out.iter_mut().enumerate() {
                *px = (BACKGROUND_COLOR[i % 3] * 255.0).round() as u8;
            }
            if let Some(depth) = depth_out {
                depth.fill(BACKGROUND_DEPTH);
            }
            return;
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        // 1. 建立 Uniform Buffer (相機矩陣)
        let camera_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Camera Buffer"),
                contents: bytemuck::cast_slice(view_proj_matrix),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
            label: None,
        });

        let color_view = self
            .color_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = self
            .depth_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let linear_depth_view = self
            .linear_depth_texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // 2. 開始畫圖！
        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: BACKGROUND_COLOR[0] as f64,
                                g: BACKGROUND_COLOR[1] as f64,
                                b: BACKGROUND_COLOR[2] as f64,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    // w_clip 線性深度輸出，背景填 BACKGROUND_DEPTH
                    Some(wgpu::RenderPassColorAttachment {
                        view: &linear_depth_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: BACKGROUND_DEPTH as f64,
                                g: 0.0,
                                b: 0.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                // 負責遮擋剔除的系統深度測試 (維持 Clear 1.0)
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            render_pass.set_pipeline(&self.pipeline);
            render_pass.set_bind_group(0, &bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.vertex_buffer.as_ref().unwrap().slice(..));
            render_pass.set_index_buffer(
                self.index_buffer.as_ref().unwrap().slice(..),
                wgpu::IndexFormat::Uint32,
            );
            render_pass.draw_indexed(0..self.indices.len() as u32, 0, 0..1);
        }

        // 3. 把 GPU 的 Texture 複製到可以讀取的 Buffer
        for (texture, buffer) in [
            (&self.color_texture, &self.output_color_buffer),
            (&self.linear_depth_texture, &self.output_depth_buffer),
        ] {
            encoder.copy_texture_to_buffer(
                wgpu::ImageCopyTexture {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::ImageCopyBuffer {
                    buffer,
                    layout: wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(self.padded_bytes_per_row),
                        rows_per_image: Some(self.height),
                    },
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
        }

        self.queue.submit(Some(encoder.finish()));

        // 4. 等待 GPU 完成並將資料讀回 CPU
        let color_slice = self.output_color_buffer.slice(..);
        let depth_slice = self.output_depth_buffer.slice(..);

        let (tx, rx) = std::sync::mpsc::channel();
        color_slice.map_async(wgpu::MapMode::Read, move |v| {
            let _ = tx.send(v);
        });
        let (tx2, rx2) = std::sync::mpsc::channel();
        depth_slice.map_async(wgpu::MapMode::Read, move |v| {
            let _ = tx2.send(v);
        });

        self.device.poll(wgpu::Maintain::Wait); // 阻塞等待 GPU
        rx.recv()
            .expect("wgpu color map_async callback dropped")
            .expect("讀回 color buffer 失敗");
        rx2.recv()
            .expect("wgpu depth map_async callback dropped")
            .expect("讀回 depth buffer 失敗");

        // 取出資料 (逐行讀取，避開每行結尾的 padding)
        let mapped_color = color_slice.get_mapped_range();
        for row in 0..self.height as usize {
            let src = row * self.padded_bytes_per_row as usize;
            let dst = row * self.width as usize * 3;
            for col in 0..self.width as usize {
                let px = src + col * 4;
                rgb_out[dst + col * 3] = mapped_color[px]; // R
                rgb_out[dst + col * 3 + 1] = mapped_color[px + 1]; // G
                rgb_out[dst + col * 3 + 2] = mapped_color[px + 2]; // B
            }
        }

        let mapped_depth = depth_slice.get_mapped_range();
        if let Some(depth) = depth_out {
            for row in 0..self.height as usize {
                let src = row * self.padded_bytes_per_row as usize;
                // 每一行只有前面的 (width * 4) bytes 是真正的深度值
                let row_bytes = &mapped_depth[src..src + self.width as usize * 4];
                let row_f32: &[f32] = bytemuck::cast_slice(row_bytes);
                let dst = row * self.width as usize;
                depth[dst..dst + self.width as usize].copy_from_slice(row_f32);
            }
        }

        drop(mapped_color);
        drop(mapped_depth);
        self.output_color_buffer.unmap();
        self.output_depth_buffer.unmap();
    }
}