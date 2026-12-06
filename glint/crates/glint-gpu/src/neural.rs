//! M5 neural denoiser: weights and the convolution stack.
//!
//! The network (trained by `tests/scripts/train_denoiser.py`) is a 3×3 dilated convolution
//! stack: 10 or 17 input channels (see [`Weights::input_channels`]), hidden width 32, dilations 1, 2, 4, 8, 1 with ReLU, then a 3-channel
//! output layer. Its output is a residual on the display-mapped noisy image. Architecture and
//! layout are documented in the training script; inference is `kernels/denoise_nn.wgsl`.

use bytemuck::{Pod, Zeroable};

/// Weights shipped with the crate (see `data/`).
pub const EMBEDDED_WEIGHTS: &[u8] = include_bytes!("../data/denoise_v1.bin");

/// One convolution layer of the stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layer {
    /// Input channels.
    pub cin: u32,
    /// Output channels.
    pub cout: u32,
    /// Dilation (zero padding equals the dilation, so the size is kept).
    pub dil: u32,
    /// Whether ReLU follows the layer.
    pub relu: bool,
    /// Offset of the weights in `Weights::blob`, in f32 units.
    pub w_off: u32,
    /// Offset of the biases in `Weights::blob`, in f32 units.
    pub b_off: u32,
}

/// Parsed weight file.
#[derive(Debug, Clone, PartialEq)]
pub struct Weights {
    /// Layers in order.
    pub layers: Vec<Layer>,
    /// All weights and biases, as f32.
    pub blob: Vec<f32>,
}

/// Input channels of the first-hit network: noisy RGB, albedo RGB, normal XYZ, depth.
pub const INPUT_CHANNELS_FIRST_HIT: u32 = 10;
/// Input channels of the two-guide network: the first-hit set followed by the through-glass set
/// (albedo RGB, normal XYZ, depth).
pub const INPUT_CHANNELS_TWO_GUIDE: u32 = 17;

impl Weights {
    /// Input channels per pixel this network consumes (10 or 17).
    pub fn input_channels(&self) -> u32 {
        self.layers.first().map_or(0, |l| l.cin)
    }

    /// Parse a `GLNW` version-1 weight file.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let word = |at: usize| -> Result<u32, String> {
            bytes
                .get(at..at + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .ok_or_else(|| "weight file truncated".to_string())
        };
        if bytes.get(0..4) != Some(b"GLNW") {
            return Err("not a GLNW weight file (is data/denoise_v1.bin trained?)".into());
        }
        if word(4)? != 1 {
            return Err("unsupported weight file version".into());
        }
        let count = word(8)? as usize;
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let at = 12 + 24 * i;
            layers.push(Layer {
                cin: word(at)?,
                cout: word(at + 4)?,
                dil: word(at + 8)?,
                relu: word(at + 12)? != 0,
                w_off: word(at + 16)?,
                b_off: word(at + 20)?,
            });
        }
        let start = 12 + 24 * count;
        let blob: Vec<f32> = bytes[start..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        for l in &layers {
            let w_end = l.w_off as usize + (l.cin * l.cout * 9) as usize;
            let b_end = l.b_off as usize + l.cout as usize;
            if w_end > blob.len() || b_end > blob.len() {
                return Err("weight offsets exceed the blob".into());
            }
        }
        let cin = layers.first().map(|l| l.cin);
        if !matches!(
            cin,
            Some(INPUT_CHANNELS_FIRST_HIT) | Some(INPUT_CHANNELS_TWO_GUIDE)
        ) || layers.last().map(|l| l.cout) != Some(3)
        {
            return Err("expected 10 or 17 input channels and 3 output channels".into());
        }
        Ok(Self { layers, blob })
    }

    /// The weights embedded in this crate.
    pub fn embedded() -> Result<Self, String> {
        Self::parse(EMBEDDED_WEIGHTS)
    }
}

/// Uniforms of one convolution layer (`ConvParams` in `kernels/denoise_nn.wgsl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ConvParams {
    /// Input channels.
    pub cin: u32,
    /// Output channels.
    pub cout: u32,
    /// Dilation.
    pub dil: u32,
    /// ReLU flag.
    pub relu: u32,
    /// Weight offset.
    pub w_off: u32,
    /// Bias offset.
    pub b_off: u32,
    /// Image width.
    pub width: u32,
    /// Image height.
    pub height: u32,
}

impl ConvParams {
    /// Parameters of `layer` for an image of `width` × `height`.
    pub fn new(layer: &Layer, width: u32, height: u32) -> Self {
        Self {
            cin: layer.cin,
            cout: layer.cout,
            dil: layer.dil,
            relu: layer.relu as u32,
            w_off: layer.w_off,
            b_off: layer.b_off,
            width,
            height,
        }
    }
}

/// Widest activation of the stack (the hidden width).
pub const HIDDEN: u32 = 32;

use crate::{GpuContext, GpuError, kernel};
use glint_shaders::Defines;
use wgpu::util::DeviceExt;

fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const RO: wgpu::BufferBindingType = wgpu::BufferBindingType::Storage { read_only: true };
const RW: wgpu::BufferBindingType = wgpu::BufferBindingType::Storage { read_only: false };

/// The convolution stack on a fixed-size image: one pass per layer, activations ping-ponged
/// between two `HIDDEN`-wide buffers. The input (10 channels, HWC) is written by the caller into
/// [`ConvChain::input`]; the output (3 channels, HWC) is in [`ConvChain::output`].
pub struct ConvChain {
    width: u32,
    height: u32,
    pipeline: wgpu::ComputePipeline,
    passes: Vec<wgpu::BindGroup>,
    /// Network input, 10 channels per pixel.
    pub input: wgpu::Buffer,
    /// Network output (residual), 3 channels per pixel.
    pub output: wgpu::Buffer,
    _uniforms: Vec<wgpu::Buffer>,
    _weights: wgpu::Buffer,
    _acts: [wgpu::Buffer; 2],
}

impl ConvChain {
    /// Build the pipeline and per-layer bind groups for a `width` × `height` image.
    pub async fn new(
        ctx: &GpuContext,
        weights: &Weights,
        width: u32,
        height: u32,
        defines: &Defines,
    ) -> Result<Self, GpuError> {
        let (module, _) = kernel::compile(ctx, "kernels/denoise_nn.wgsl", defines).await?;
        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nn-conv-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    bgl_entry(1, RO),
                    bgl_entry(2, RO),
                    bgl_entry(3, RW),
                ],
            });
        let layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("nn-conv-layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let pipeline =
            kernel::compute_pipeline(ctx, "nn-conv", &module, "conv", Some(&layout)).await?;

        let pixels = width as u64 * height as u64;
        let storage = |label: &str, floats: u64| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (pixels * floats * 4).max(16),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let input = storage("nn-input", weights.input_channels() as u64);
        let output = storage("nn-output", 3);
        let acts = [
            storage("nn-act-a", HIDDEN as u64),
            storage("nn-act-b", HIDDEN as u64),
        ];
        let weights_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("nn-weights"),
                contents: bytemuck::cast_slice(&weights.blob),
                usage: wgpu::BufferUsages::STORAGE,
            });

        // Layer i reads `input` (i = 0) or the buffer layer i-1 wrote, and writes `output` (last
        // layer) or activation buffer i % 2.
        let n = weights.layers.len();
        let mut uniforms = Vec::with_capacity(n);
        let mut passes = Vec::with_capacity(n);
        for (i, layer) in weights.layers.iter().enumerate() {
            let u = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("nn-conv-params"),
                    contents: bytemuck::bytes_of(&ConvParams::new(layer, width, height)),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let src: &wgpu::Buffer = if i == 0 { &input } else { &acts[(i - 1) % 2] };
            let dst: &wgpu::Buffer = if i + 1 == n { &output } else { &acts[i % 2] };
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("nn-conv-bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: weights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: dst.as_entire_binding(),
                    },
                ],
            });
            passes.push(bg);
            uniforms.push(u);
        }
        Ok(Self {
            width,
            height,
            pipeline,
            passes,
            input,
            output,
            _uniforms: uniforms,
            _weights: weights_buf,
            _acts: acts,
        })
    }

    /// Record the convolution passes into `enc` (the input must already be written).
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder) {
        for bg in &self.passes {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nn-conv"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
    }
}

/// Run the network on a raw input (`height × width × 10`, HWC) and return the residual
/// (`height × width × 3`). Used to check the GPU stack against the PyTorch reference.
pub async fn infer_raw(
    ctx: &GpuContext,
    weights: &Weights,
    input: &[f32],
    width: u32,
    height: u32,
) -> Result<Vec<f32>, GpuError> {
    let chain = ConvChain::new(ctx, weights, width, height, &Defines::default()).await?;
    ctx.queue
        .write_buffer(&chain.input, 0, bytemuck::cast_slice(input));
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nn-infer"),
        });
    chain.encode(&mut enc);
    ctx.queue.submit(Some(enc.finish()));
    let bytes = crate::readback::read_buffer(ctx, &chain.output, chain.output.size()).await?;
    Ok(bytemuck::cast_slice::<u8, f32>(&bytes)[..(width * height * 3) as usize].to_vec())
}
