use wgpu::util::DeviceExt;
use bytemuck::{Pod, Zeroable};

// 頂點結構
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    color: [f32; 3],
}

pub struct MeshRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,
    index_count: u32,
    
    // 用於存取畫面的 Texture 與 Buffer
    color_texture: wgpu::Texture,
    depth_texture: wgpu::Texture,
    output_color_buffer: wgpu::Buffer,
    output_depth_buffer: wgpu::Buffer,
    
    width: u32,
    height: u32,
}

impl MeshRenderer {
    pub async fn new(width: u32, height: u32) -> Self {
        // 1. 初始化 GPU 設備
        let instance = wgpu::Instance::default();
        let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions::default()).await.unwrap();
        let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor::default(), None).await.unwrap();

        // 2. 準備 Shader (WGSL 格式)
        let shader_source = "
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
                out.clip_position = camera.view_proj * vec4<f32>(model.position, 1.0); // 修正 Y 軸方向以對齊 OpenCV/PyTorch 習慣
                out.clip_position.y = -out.clip_position.y;
                out.color = model.color;
                out.w_clip = out.clip_position.w; // 擷取 w_clip
                return out;
            }

            // 定義雙輸出：同時畫 RGB 和 深度
            struct FragmentOutput {
                @location(0) color: vec4<f32>,
                @location(1) linear_depth: f32,
            };

            @fragment
            fn fs_main(in: VertexOutput) -> FragmentOutput {
                var out: FragmentOutput;
                out.color = vec4<f32>(in.color, 1.0);
                out.linear_depth = in.w_clip; // 輸出真實深度
                return out;
            }
        ";
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Mesh Shader"),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });

        // 3. 建立 Pipeline (開啟深度測試)
        // let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        //     label: None, bind_group_layouts: &[], push_constant_ranges: &[],
        // });
        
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
                        format: wgpu::TextureFormat::Rgba8UnormSrgb,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    // Target 1: Linear Depth (對應 out.linear_depth)
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Float,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })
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
            label: None, size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        };
        let color_texture = device.create_texture(&tex_desc);
        
        // let depth_tex_desc = wgpu::TextureDescriptor {
        //     format: wgpu::TextureFormat::Depth32Float,
        //     ..tex_desc
        // };
        // let depth_texture = device.create_texture(&depth_tex_desc);

        // 專門存 w_clip 的貼圖
        let linear_depth_desc = wgpu::TextureDescriptor {
            format: wgpu::TextureFormat::R32Float, // 單通道 32-bit float
            ..tex_desc // 繼承大小設定
        };
        let linear_depth_texture = device.create_texture(&linear_depth_desc);

        // 每行像素的 byte 數必須是 256 的倍數 (wgpu 的硬性規定)
        let bytes_per_pixel = 4; // RGBA
        let unpadded_bytes_per_row = width * bytes_per_pixel;
        let padded_bytes_per_row = (unpadded_bytes_per_row + 255) & !255;

        let output_color_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Output Color Buffer"),
            size: (padded_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let output_depth_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Output Depth Buffer"),
            size: (padded_bytes_per_row * height) as u64, // Depth 是 f32 (4 bytes)
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            device, queue, pipeline,
            vertex_buffer: None, index_buffer: None, index_count: 0,
            color_texture, depth_texture, output_color_buffer, output_depth_buffer,
            width, height,
        }
    }

    /// 載入點雲/網格資料到 GPU
    pub fn load_mesh(&mut self, verts: &[f32], colors: &[f32], faces: &[i32]) {
        let mut vertices = Vec::with_capacity(verts.len() / 3);
        for i in 0..(verts.len() / 3) {
            vertices.push(Vertex {
                position: [verts[i*3], verts[i*3+1], verts[i*3+2]],
                color: [colors[i*3], colors[i*3+1], colors[i*3+2]],
            });
        }

        self.vertex_buffer = Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Vertex Buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        }));

        // 把 i32 轉 u32
        let indices: Vec<u32> = faces.iter().map(|&x| x as u32).collect();
        self.index_count = indices.len() as u32;
        self.index_buffer = Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Index Buffer"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        }));
    }

    /// 渲染並回傳 (RGB 陣列, Depth 陣列)
    pub async fn render(&self, view_proj_matrix: &[f32; 16]) -> (Vec<u8>, Vec<f32>) {
        if self.index_count == 0 { return (vec![], vec![]); }

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        // 1. 建立 Uniform Buffer (相機矩陣)
        let camera_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Camera Buffer"),
            contents: bytemuck::cast_slice(view_proj_matrix),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: camera_buffer.as_entire_binding() }],
            label: None,
        });

        let color_view = self.color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        // let depth_view = self.depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let linear_depth_view = self.linear_depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // 2. 開始畫圖！
        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &color_view, resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::WHITE), store: wgpu::StoreOp::Store },
                    }),
                    // w_clip 深度輸出
                    Some(wgpu::RenderPassColorAttachment {
                        view: &linear_depth_view, resolve_target: None,
                        // 🌟 背景深度設為 -1.0 對齊 Python bg_mask
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: -1.0, g: 0.0, b: 0.0, a: 0.0 }), store: wgpu::StoreOp::Store },
                    })
                ],
                // 負責遮擋剔除的系統深度測試 (維持 Clear 1.0)
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            render_pass.set_pipeline(&self.pipeline);
            render_pass.set_bind_group(0, &bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.vertex_buffer.as_ref().unwrap().slice(..));
            render_pass.set_index_buffer(self.index_buffer.as_ref().unwrap().slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..self.index_count, 0, 0..1);
        }

        // 3. 把 GPU 的 Texture 複製到可以讀取的 Buffer
        let bytes_per_pixel = 4;
        let padded_bytes_per_row = (self.width * bytes_per_pixel + 255) & !255;

        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture { texture: &self.color_texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::ImageCopyBuffer { buffer: &self.output_color_buffer, layout: wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(padded_bytes_per_row), rows_per_image: Some(self.height) } },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 }
        );
        
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture { texture: &self.linear_depth_texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::ImageCopyBuffer { buffer: &self.output_depth_buffer, layout: wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(padded_bytes_per_row), rows_per_image: Some(self.height) } },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 }
        );

        self.queue.submit(Some(encoder.finish()));

        // 4. 等待 GPU 完成並將資料讀回 CPU
        let color_slice = self.output_color_buffer.slice(..);
        let depth_slice = self.output_depth_buffer.slice(..);
        
        let (tx, rx) = std::sync::mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
        color_slice.map_async(wgpu::MapMode::Read, move |v| tx.send(v).unwrap());
        
        self.device.poll(wgpu::Maintain::Wait); // 阻塞等待 GPU
        rx.recv().unwrap().unwrap(); // 使用 recv()，第一個 unwrap 解開 channel，第二個解開 wgpu 的 Result

        let (tx2, rx2) = std::sync::mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
        depth_slice.map_async(wgpu::MapMode::Read, move |v| tx2.send(v).unwrap());
        
        self.device.poll(wgpu::Maintain::Wait);
        rx2.recv().unwrap().unwrap();

        // 取出資料 (把 Padded RGBA 轉成乾淨的 RGB)
        let mapped_color = color_slice.get_mapped_range();
        let mut final_rgb = Vec::with_capacity((self.width * self.height * 3) as usize);
        for row in 0..self.height {
            let start = (row * padded_bytes_per_row) as usize;
            for col in 0..self.width {
                let px = start + (col * 4) as usize;
                final_rgb.push(mapped_color[px]);     // R
                final_rgb.push(mapped_color[px + 1]); // G
                final_rgb.push(mapped_color[px + 2]); // B
            }
        }

        // let mapped_depth = depth_slice.get_mapped_range();
        // let final_depth = bytemuck::cast_slice(&mapped_depth).to_vec();

        let mapped_depth = depth_slice.get_mapped_range();
        
        // 逐行讀取，避開每行結尾的 Padding 廢資料
        let mut final_depth = Vec::with_capacity((self.width * self.height) as usize);
        for row in 0..self.height {
            let start = (row * padded_bytes_per_row) as usize;
            // 每一行只有前面的 (width * 4) bytes 是真正的深度值
            let row_valid_bytes = &mapped_depth[start .. start + (self.width * 4) as usize];
            let row_f32: &[f32] = bytemuck::cast_slice(row_valid_bytes);
            final_depth.extend_from_slice(row_f32);
        }

        drop(mapped_color);
        drop(mapped_depth);
        self.output_color_buffer.unmap();
        self.output_depth_buffer.unmap();

        (final_rgb, final_depth)
    }
}