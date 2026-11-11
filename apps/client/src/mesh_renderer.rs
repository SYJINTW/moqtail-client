// Mesh render backend: pure Rust + wgpu, no CUDA; conventional triangle rasterization, enabled by the metadata's rasterizer.backend.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Linear depth of the background (no triangle covers it); matches the Python bg_mask convention.
pub const BACKGROUND_DEPTH: f32 = -1.0;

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
        // flip Y to match the OpenCV/PyTorch convention
        out.clip_position.y = -out.clip_position.y;
        out.color = model.color;
        out.w_clip = out.clip_position.w; // w_clip is the linear depth
        return out;
    }

    // two outputs: RGB and depth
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
    // accumulated mesh on the CPU; new layers add to it instead of replacing it
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    vertex_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,

    // offscreen render targets and the CPU readback buffers
    color_texture: wgpu::Texture,
    // occlusion depth test, GPU only
    depth_texture: wgpu::Texture,
    // w_clip, the linear depth that is output
    linear_depth_texture: wgpu::Texture,
    output_color_buffer: wgpu::Buffer,
    output_depth_buffer: wgpu::Buffer,

    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
}

impl MeshRenderer {
    pub async fn new(width: u32, height: u32) -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .ok_or_else(|| "找不到任何可用的 GPU adapter (wgpu)".to_string())?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await
            .map_err(|e| format!("無法建立 wgpu device: {e:?}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Mesh Shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });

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
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    // Target 1: linear depth (out.linear_depth); R32Float cannot blend, so None.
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
                cull_mode: None, // no culling: both sides visible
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
            format: wgpu::TextureFormat::Rgba8Unorm,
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
            format: wgpu::TextureFormat::R32Float, // single channel
            ..tex_desc
        });

        // wgpu requires bytes per row to be a multiple of 256;
        // RGBA8 and R32Float are both 4 bytes/pixel, so they share one stride.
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

    /// Appends a mesh. verts/colors are 3 f32 per vertex, faces 3 indices per triangle.
    ///
    /// Like the 3DGS update_gaussians_on_gpu, the next draw is mesh_0 + mesh_1, not only mesh_1;
    /// the new face indices are relative to its own vertices, so they are shifted by the accumulated vertex count.
    pub fn add_mesh(&mut self, verts: &[f32], colors: &[f32], faces: &[i32]) {
        let base = self.vertices.len() as u32;
        let num_verts = verts.len() / 3;
        self.vertices.reserve(num_verts);
        for i in 0..num_verts {
            // Missing colors (no red/green/blue and no f_dc) become gray.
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

        // i32 to u32, shifted to the accumulated position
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

    /// Accumulated (vertices, triangles)
    pub fn mesh_stats(&self) -> (usize, usize) {
        (self.vertices.len(), self.indices.len() / 3)
    }

    /// Renders one frame. `rgb_out` must hold width*height*3 bytes, `depth_out` (if given) width*height floats.
    ///
    /// Synchronous: map_async with `device.poll(Maintain::Wait)` blocks anyway, so the render thread calls it directly.
    pub fn render_into(
        &self,
        view_proj_matrix: &[f32; 16],
        rgb_out: &mut [u8],
        depth_out: Option<&mut [f32]>,
    ) {
        // Black background until the first triangles arrive, so downstream never gets an empty buffer.
        if self.indices.is_empty() || self.vertex_buffer.is_none() {
            rgb_out.fill(0);
            if let Some(depth) = depth_out {
                depth.fill(BACKGROUND_DEPTH);
            }
            return;
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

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

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    // w_clip linear depth output; the background is BACKGROUND_DEPTH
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
                // occlusion depth test (stays Clear 1.0)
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

        self.device.poll(wgpu::Maintain::Wait); // blocks until the GPU is done
        rx.recv()
            .expect("wgpu color map_async callback dropped")
            .expect("讀回 color buffer 失敗");
        rx2.recv()
            .expect("wgpu depth map_async callback dropped")
            .expect("讀回 depth buffer 失敗");

        // row by row, skipping the padding at the end of each row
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
                // only the first (width * 4) bytes of a row are depth values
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