//! # glint-web
//!
//! wasm-bindgen bindings: the browser entry point of the Glint engine. The
//! TypeScript wrapper in `web/src/glint.ts` is the public API; this module is
//! its low-level backend and is not meant to be used directly.
//!
//! Device-loss recovery is driven from TypeScript: when [`GlintWeb::is_lost`]
//! turns true, the wrapper calls `free()` and creates a new instance on the
//! same canvas.

#[cfg(target_arch = "wasm32")]
mod web {
    use glint_core::Camera;
    use glint_core::{RenderSettings, Scene};
    use glint_gpu::{
        ContextOptions, DisplaySettings, GpuContext, PathTracer, PathTracerOptions, selftest,
    };
    use wasm_bindgen::prelude::*;

    /// Install the panic hook and console logger (idempotent).
    #[wasm_bindgen(start)]
    pub fn init() {
        console_error_panic_hook::set_once();
        let _ = console_log::init_with_level(log::Level::Info);
    }

    /// Engine instance bound to one canvas.
    #[wasm_bindgen]
    pub struct GlintWeb {
        ctx: GpuContext,
        surface: glint_gpu::wgpu::Surface<'static>,
        config: glint_gpu::wgpu::SurfaceConfiguration,
        renderer: PathTracer,
        /// Frames submitted by `frame()`, and frames the GPU has finished (counted from
        /// `onSubmittedWorkDone`). The difference is the GPU backlog the render loop paces on.
        submitted: u32,
        completed: std::sync::Arc<std::sync::atomic::AtomicU32>,
    }

    fn js_err(e: impl std::fmt::Display) -> JsError {
        JsError::new(&e.to_string())
    }

    /// Tile edge used by the browser build. Each tile is one GPU submission, so
    /// larger tiles mean fewer submissions and less overhead on phones. The image
    /// is identical at any tile size (verified bit-exact on Cornell).
    const BROWSER_TILE_PX: u32 = 512;
    /// Largest environment-map width kept in GPU memory, in texels (a 2048×1024 map with its
    /// sampling tables is about 50 MB; larger files are box-filtered down).
    const ENV_MAX_WIDTH_PX: u32 = 2048;
    /// Width of the procedural sky image, in texels (fine enough for a 0.5° sun disc).
    const SKY_WIDTH_PX: u32 = 1024;

    /// Full-quality options, or the two-bounce preview when `preview` is set,
    /// with the browser tile size.
    fn preview_options(preview: bool) -> PathTracerOptions {
        let base = if preview {
            PathTracerOptions::preview()
        } else {
            PathTracerOptions::default()
        };
        PathTracerOptions {
            tile_size: BROWSER_TILE_PX,
            ..base
        }
    }

    /// Parse glTF JSON with its external resources: `data` holds every resource
    /// concatenated, and `lengths[i]` bytes belong to `names[i]`.
    fn load_gltf(
        json: &[u8],
        names: Vec<String>,
        lengths: Vec<u32>,
        data: Vec<u8>,
    ) -> Result<glint_io::gltf::GltfScene, JsError> {
        if names.len() != lengths.len() {
            return Err(JsError::new("names and lengths differ in length"));
        }
        let mut resources = std::collections::HashMap::new();
        let mut at = 0usize;
        for (name, len) in names.into_iter().zip(lengths) {
            let end = at + len as usize;
            let bytes = data
                .get(at..end)
                .ok_or_else(|| JsError::new("resource data is shorter than its lengths"))?;
            resources.insert(name, bytes.to_vec());
            at = end;
        }
        glint_io::gltf::load_from_memory(json, &resources).map_err(js_err)
    }

    /// A parsed glTF scene, loaded once and shared by every engine created from
    /// it, so repeated runs do not reload the scene into wasm memory.
    #[wasm_bindgen]
    pub struct GlintScene {
        scene: std::rc::Rc<Scene>,
    }

    impl GlintScene {
        fn instance_of(&self, index: u32) -> Result<&glint_core::Instance, JsError> {
            let object = self
                .scene
                .objects
                .get(index as usize)
                .ok_or_else(|| JsError::new("no such object"))?;
            self.scene
                .instances
                .get(object.instance as usize)
                .ok_or_else(|| JsError::new("object has no instance"))
        }
    }

    #[wasm_bindgen]
    impl GlintScene {
        /// Another handle to the same scene. wasm-bindgen moves a handle into
        /// `createScene`, so pass `cloneHandle()` and keep the original.
        #[wasm_bindgen(js_name = cloneHandle)]
        pub fn clone_handle(&self) -> GlintScene {
            GlintScene {
                scene: self.scene.clone(),
            }
        }
    }

    /// A decoded environment image (equirectangular, linear RGB), kept so rotation and
    /// intensity can change without decoding the file again.
    #[wasm_bindgen]
    pub struct GlintEnvImage {
        width: u32,
        height: u32,
        rgb: std::rc::Rc<Vec<[f32; 3]>>,
    }

    #[wasm_bindgen]
    impl GlintEnvImage {
        /// Width in texels after any downsampling.
        #[wasm_bindgen(getter)]
        pub fn width(&self) -> u32 {
            self.width
        }

        /// Height in texels after any downsampling.
        #[wasm_bindgen(getter)]
        pub fn height(&self) -> u32 {
            self.height
        }
    }

    /// Decode a Radiance `.hdr` file into an environment image, box-filtered down so its width
    /// is at most `max_width` texels (0: 2048).
    #[wasm_bindgen(js_name = decodeHdr)]
    pub fn decode_hdr(bytes: Vec<u8>, max_width: u32) -> Result<GlintEnvImage, JsError> {
        let (w, h, rgb) = glint_io::hdr::decode_hdr_rgb(&bytes).map_err(js_err)?;
        let max = if max_width == 0 {
            ENV_MAX_WIDTH_PX
        } else {
            max_width
        };
        let (width, height, rgb) = glint_core::envmap::downsample_rgb(w, h, rgb, max);
        if !glint_core::envmap::has_light(&rgb) {
            return Err(JsError::new(
                "the .hdr image is black or holds invalid values, so it cannot light the scene",
            ));
        }
        Ok(GlintEnvImage {
            width,
            height,
            rgb: std::rc::Rc::new(rgb),
        })
    }

    /// A procedural clear sky with a sun, as an environment image. Angles in degrees: the sun's
    /// elevation above the horizon and its azimuth around +y; `sun` is the disc's radiance.
    #[wasm_bindgen(js_name = skyImage)]
    pub fn sky_image(elevation_deg: f32, azimuth_deg: f32, sun: f32) -> GlintEnvImage {
        let (el, az) = (elevation_deg.to_radians(), azimuth_deg.to_radians());
        let dir = [el.cos() * az.cos(), el.sin(), el.cos() * az.sin()];
        let env = glint_core::envmap::EnvMap::procedural_sky(
            SKY_WIDTH_PX,
            SKY_WIDTH_PX / 2,
            dir,
            sun.max(0.0),
        );
        GlintEnvImage {
            width: env.width,
            height: env.height,
            rgb: std::rc::Rc::new(env.rgb),
        }
    }

    #[wasm_bindgen]
    impl GlintScene {
        /// A handle to this scene lit by `env`, turned `rotation_deg` around the vertical axis and
        /// scaled by `intensity`. The map replaces the constant environment.
        #[wasm_bindgen(js_name = withEnvironmentMap)]
        pub fn with_environment_map(
            &self,
            env: &GlintEnvImage,
            intensity: f32,
            rotation_deg: f32,
        ) -> Result<GlintScene, JsError> {
            let rgb = glint_core::envmap::rotate_scale_rgb(
                env.width,
                env.height,
                &env.rgb,
                rotation_deg,
                intensity,
            );
            if !glint_core::envmap::has_light(&rgb) {
                return Err(JsError::new("environment intensity must be greater than 0"));
            }
            let mut scene = (*self.scene).clone();
            scene.envmap = Some(glint_core::envmap::EnvMap::new(env.width, env.height, rgb));
            Ok(GlintScene {
                scene: std::rc::Rc::new(scene),
            })
        }

        /// A handle to this scene without its environment map (the constant environment applies).
        #[wasm_bindgen(js_name = withoutEnvironmentMap)]
        pub fn without_environment_map(&self) -> GlintScene {
            let mut scene = (*self.scene).clone();
            scene.envmap = None;
            GlintScene {
                scene: std::rc::Rc::new(scene),
            }
        }

        /// Whether the scene has an environment map.
        #[wasm_bindgen(getter, js_name = hasEnvironmentMap)]
        pub fn has_environment_map(&self) -> bool {
            self.scene.envmap.is_some()
        }

        /// A handle to this scene with softboxes added. `v` holds 11 numbers per softbox: centre
        /// xyz, facing xyz (the side that emits, towards the scene), width, height and radiance
        /// rgb. Softboxes are one-sided emissive quads; pass the same base handle each time, since
        /// the boxes are appended to the scene.
        #[wasm_bindgen(js_name = withSoftboxes)]
        pub fn with_softboxes(&self, v: Vec<f32>) -> Result<GlintScene, JsError> {
            if !v.len().is_multiple_of(11) || v.iter().any(|x| !x.is_finite()) {
                return Err(JsError::new(
                    "softboxes need 11 finite numbers each: centre, facing, width, height, radiance",
                ));
            }
            let mut scene = (*self.scene).clone();
            for b in v.chunks_exact(11) {
                scene
                    .add_softbox(
                        [b[0], b[1], b[2]],
                        [b[3], b[4], b[5]],
                        b[6],
                        b[7],
                        [b[8], b[9], b[10]],
                    )
                    .map_err(js_err)?;
            }
            Ok(GlintScene {
                scene: std::rc::Rc::new(scene),
            })
        }

        /// Names of the editable objects, in the order `objectTransform` and
        /// `withObjectTransform` index them.
        #[wasm_bindgen(js_name = objectNames)]
        pub fn object_names(&self) -> Vec<String> {
            self.scene.objects.iter().map(|o| o.name.clone()).collect()
        }

        /// The transform of object `index`, as 16 column-major numbers.
        #[wasm_bindgen(js_name = objectTransform)]
        pub fn object_transform(&self, index: u32) -> Result<Vec<f32>, JsError> {
            let inst = self.instance_of(index)?;
            Ok(inst.transform.iter().flatten().copied().collect())
        }

        /// A new scene with object `index` moved to a transform given as 16 column-major
        /// numbers. The scene is shared with this handle until you replace it.
        #[wasm_bindgen(js_name = withObjectTransform)]
        pub fn with_object_transform(
            &self,
            index: u32,
            m: Vec<f32>,
        ) -> Result<GlintScene, JsError> {
            if m.len() != 16 || m.iter().any(|x| !x.is_finite()) {
                return Err(JsError::new("an object transform needs 16 finite numbers"));
            }
            let instance = self
                .scene
                .objects
                .get(index as usize)
                .ok_or_else(|| JsError::new("no such object"))?
                .instance;
            let mut transform = [[0.0f32; 4]; 4];
            for (c, col) in m.chunks_exact(4).enumerate() {
                transform[c].copy_from_slice(col);
            }
            let mut scene = (*self.scene).clone();
            scene
                .set_instance_transform(instance, transform)
                .map_err(js_err)?;
            Ok(GlintScene {
                scene: std::rc::Rc::new(scene),
            })
        }

        /// The nearest surface along a ray, for picking. `ray` holds origin xyz and direction xyz.
        /// Returns `[t, px, py, pz, nx, ny, nz, material, object]` (the normal faces the ray;
        /// `object` is the index into `objectNames`, or -1), or an empty
        /// array on a miss. Brute force over static triangles, instanced objects and spheres.
        pub fn raycast(&self, ray: Vec<f32>) -> Result<Vec<f32>, JsError> {
            if ray.len() != 6 || ray.iter().any(|x| !x.is_finite()) {
                return Err(JsError::new(
                    "raycast needs 6 finite numbers: origin xyz, direction xyz",
                ));
            }
            let o = [ray[0], ray[1], ray[2]];
            let d = [ray[3], ray[4], ray[5]];
            Ok(
                match glint_core::intersect::closest_hit(&self.scene, o, d) {
                    Some(h) => vec![
                        h.t,
                        h.point[0],
                        h.point[1],
                        h.point[2],
                        h.normal[0],
                        h.normal[1],
                        h.normal[2],
                        h.material as f32,
                        // The object hit (its index in `objectNames`), or -1 for other surfaces.
                        h.instance
                            .and_then(|i| self.scene.objects.iter().position(|o| o.instance == i))
                            .map_or(-1.0, |p| p as f32),
                    ],
                    None => Vec::new(),
                },
            )
        }
    }

    /// Parse glTF JSON and its resources once; layout as in `GlintWeb.createGltf`.
    #[wasm_bindgen(js_name = loadGltf)]
    pub fn load_gltf_scene(
        json: Vec<u8>,
        names: Vec<String>,
        lengths: Vec<u32>,
        data: Vec<u8>,
    ) -> Result<GlintScene, JsError> {
        let mut g = load_gltf(&json, names, lengths, data)?;
        g.frame(0.0, 0.5);
        Ok(GlintScene {
            scene: std::rc::Rc::new(g.scene),
        })
    }

    /// Like `loadGltf`, with the overhead area light's radiance (0: none) and the constant
    /// environment radiance used when the scene is framed.
    #[wasm_bindgen(js_name = loadGltfLit)]
    pub fn load_gltf_lit(
        json: Vec<u8>,
        names: Vec<String>,
        lengths: Vec<u32>,
        data: Vec<u8>,
        light: f32,
        env: f32,
    ) -> Result<GlintScene, JsError> {
        let mut g = load_gltf(&json, names, lengths, data)?;
        g.frame(light.max(0.0), env.max(0.0));
        Ok(GlintScene {
            scene: std::rc::Rc::new(g.scene),
        })
    }

    /// A built-in scene by name (see `Scene::builtin`), as a scene handle for `createScene`.
    #[wasm_bindgen(js_name = builtinScene)]
    pub fn builtin_scene(name: String) -> Result<GlintScene, JsError> {
        let scene = Scene::builtin(&name)
            .ok_or_else(|| JsError::new(&format!("unknown built-in scene {name}")))?;
        Ok(GlintScene {
            scene: std::rc::Rc::new(scene),
        })
    }

    /// Options for `mode` (0 full, 1 preview, 2 ray-traced, 3 wavefront) and tile (0 = browser
    /// default). Flag bits: 16 GPU ray counting (megakernel), 32 manifold NEE (M6), 64 path
    /// guiding (M6; both megakernel only), 128 à-trous denoiser, 256 neural denoiser, 512 spectral
    /// transport with dispersion (megakernel only; scenes must be grey, see `PathTracerOptions`).
    fn mode_options(mode: u32, tile: u32) -> Result<PathTracerOptions, JsError> {
        let count_rays = mode & 16 != 0;
        let mnee = mode & 32 != 0;
        let guiding = mode & 64 != 0;
        let denoise = mode & (128 | 256) != 0;
        let denoise_neural = mode & 256 != 0;
        let spectral = mode & 512 != 0;
        let kind = mode & 15;
        let base = match kind {
            0 => PathTracerOptions::default(),
            1 => PathTracerOptions::preview(),
            2 => PathTracerOptions::ray_traced(),
            3 => PathTracerOptions {
                wavefront: true,
                ..PathTracerOptions::default()
            },
            _ => {
                return Err(JsError::new(
                    "mode must be 0 (full), 1 (preview) or 2 (ray-traced)",
                ));
            }
        };
        if (count_rays || mnee || guiding) && base.wavefront {
            return Err(JsError::new(
                "ray counting, manifold NEE and guiding need the megakernel, not mode 3",
            ));
        }
        if spectral && (base.wavefront || guiding) {
            return Err(JsError::new(
                "spectral mode needs the megakernel (not mode 3) and cannot be combined with path guiding",
            ));
        }
        Ok(PathTracerOptions {
            count_rays,
            mnee,
            guiding,
            spectral,
            denoise,
            denoise_neural,
            tile_size: if tile == 0 { BROWSER_TILE_PX } else { tile },
            ..base
        })
    }

    #[wasm_bindgen]
    impl GlintWeb {
        /// Create an engine on a scene from `loadGltf`. Pass `scene.cloneHandle()`
        /// so the original handle stays valid for the next run.
        #[wasm_bindgen(js_name = createScene)]
        pub async fn create_scene(
            canvas: web_sys::HtmlCanvasElement,
            mode: u32,
            tile: u32,
            scene: GlintScene,
        ) -> Result<GlintWeb, JsError> {
            let base = mode_options(mode, tile)?;
            let shared = scene.scene.clone();
            Self::with_scene(canvas, &shared, 1, false, base).await
        }

        /// Create the engine on `canvas`. Rejects with a readable message if
        /// WebGPU is unavailable or device creation fails.
        pub async fn create(
            canvas: web_sys::HtmlCanvasElement,
            seed: u32,
            brute_force: bool,
            preview: bool,
        ) -> Result<GlintWeb, JsError> {
            let cornell = Scene::cornell_box();
            Self::with_scene(
                canvas,
                &cornell,
                seed,
                brute_force,
                preview_options(preview),
            )
            .await
        }

        /// Create the engine on a glTF scene. `json` is glTF JSON or a GLB. External
        /// resources (buffers, images) are given as `names[i]`, each `lengths[i]`
        /// bytes long, with all bytes concatenated in `data`. The camera is framed
        /// with no panel light and a constant environment of 0.5.
        #[wasm_bindgen(js_name = createGltf)]
        pub async fn create_gltf(
            canvas: web_sys::HtmlCanvasElement,
            preview: bool,
            json: Vec<u8>,
            names: Vec<String>,
            lengths: Vec<u32>,
            data: Vec<u8>,
        ) -> Result<GlintWeb, JsError> {
            let mut g = load_gltf(&json, names, lengths, data)?;
            g.frame(0.0, 0.5);
            Self::with_scene(canvas, &g.scene, 1, false, preview_options(preview)).await
        }

        /// Like `createGltf`, with an explicit mode and tile size. `mode`: 0 full,
        /// 1 preview (two bounces), 2 ray-traced (one bounce, direct light only), plus
        /// flag bits 32 (manifold NEE) and 64 (path guiding), both megakernel only.
        /// `tile`: tile edge in pixels; 0 keeps the default.
        #[wasm_bindgen(js_name = createGltfMode)]
        pub async fn create_gltf_mode(
            canvas: web_sys::HtmlCanvasElement,
            mode: u32,
            tile: u32,
            json: Vec<u8>,
            names: Vec<String>,
            lengths: Vec<u32>,
            data: Vec<u8>,
        ) -> Result<GlintWeb, JsError> {
            let mnee = mode & 32 != 0;
            let guiding = mode & 64 != 0;
            let base = match mode & 15 {
                0 => PathTracerOptions::default(),
                1 => PathTracerOptions::preview(),
                2 => PathTracerOptions::ray_traced(),
                _ => {
                    return Err(JsError::new(
                        "mode must be 0 (full), 1 (preview) or 2 (ray-traced)",
                    ));
                }
            };
            let base = PathTracerOptions {
                tile_size: if tile == 0 { BROWSER_TILE_PX } else { tile },
                mnee,
                guiding,
                ..base
            };
            let mut g = load_gltf(&json, names, lengths, data)?;
            g.frame(0.0, 0.5);
            Self::with_scene(canvas, &g.scene, 1, false, base).await
        }

        /// Create an engine on a built-in scene by name (see `Scene::builtin`, e.g.
        /// `glass-water-caustic`). `mode` as in `createScene` (bits 16, 32 and 64 toggle ray
        /// counting, manifold NEE and path guiding). `tile`: tile edge in pixels; 0 keeps the
        /// default.
        #[wasm_bindgen(js_name = createBuiltin)]
        pub async fn create_builtin(
            canvas: web_sys::HtmlCanvasElement,
            name: String,
            mode: u32,
            tile: u32,
        ) -> Result<GlintWeb, JsError> {
            let scene = Scene::builtin(&name)
                .ok_or_else(|| JsError::new(&format!("unknown built-in scene {name}")))?;
            let base = mode_options(mode, tile)?;
            Self::with_scene(canvas, &scene, 1, false, base).await
        }

        async fn with_scene(
            canvas: web_sys::HtmlCanvasElement,
            scene: &Scene,
            seed: u32,
            brute_force: bool,
            base: PathTracerOptions,
        ) -> Result<GlintWeb, JsError> {
            use glint_gpu::wgpu;
            let (width, height) = (canvas.width().max(1), canvas.height().max(1));
            let instance = GpuContext::create_instance();
            let surface = instance
                .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
                .map_err(js_err)?;
            let ctx =
                GpuContext::with_instance(instance, Some(&surface), &ContextOptions::default())
                    .await
                    .map_err(js_err)?;

            let surface_caps = surface.get_capabilities(&ctx.adapter);
            // Prefer a non-sRGB format: canvases are typically bgra8unorm and
            // the present shader then applies the sRGB OETF itself.
            let format = surface_caps
                .formats
                .iter()
                .copied()
                .find(|f| !f.is_srgb())
                .or_else(|| surface_caps.formats.first().copied())
                .ok_or_else(|| JsError::new("canvas reports no supported formats"))?;
            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                width,
                height,
                present_mode: wgpu::PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: surface_caps.alpha_modes[0],
                view_formats: vec![],
                color_space: wgpu::SurfaceColorSpace::Auto,
            };
            surface.configure(&ctx.device, &config);

            let settings = RenderSettings {
                width,
                height,
                seed,
            };
            let opts = PathTracerOptions {
                present_format: Some(format),
                present_aces: true,
                use_bvh: !brute_force,
                ..base
            };
            let renderer = PathTracer::new(&ctx, scene, settings, opts)
                .await
                .map_err(js_err)?;
            Ok(GlintWeb {
                ctx,
                surface,
                config,
                renderer,
                submitted: 0,
                completed: Default::default(),
            })
        }

        /// Multi-line adapter/feature/limit summary.
        pub fn capabilities(&self) -> String {
            self.ctx.caps.summary()
        }

        /// Adapter name.
        #[wasm_bindgen(getter, js_name = adapterName)]
        pub fn adapter_name(&self) -> String {
            self.ctx.caps.adapter_name.clone()
        }

        /// Run the hash kernel and compare with the CPU reference.
        /// Resolves to `[count, dispatches, mismatches]`.
        #[wasm_bindgen(js_name = selfTest)]
        pub async fn self_test(&self, count: u32, seed: u32) -> Result<Vec<u32>, JsError> {
            let r = selftest::run_hash_selftest(&self.ctx, count, seed)
                .await
                .map_err(js_err)?;
            Ok(vec![r.count, r.dispatches, r.mismatches])
        }

        /// Accumulate `samples` samples and present. Returns total samples.
        pub fn frame(&mut self, samples: u32) -> Result<u32, JsError> {
            use glint_gpu::wgpu::CurrentSurfaceTexture as T;
            self.ctx.check_alive().map_err(js_err)?;
            // Each tile of each sample is its own submission (watchdog safety).
            self.renderer.render_samples(&self.ctx, samples);
            self.submitted = self.submitted.wrapping_add(1);
            let done = self.completed.clone();
            self.ctx.queue.on_submitted_work_done(move || {
                done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            });
            let frame = match self.surface.get_current_texture() {
                T::Success(t) | T::Suboptimal(t) => t,
                T::Outdated | T::Lost => {
                    self.surface.configure(&self.ctx.device, &self.config);
                    return Ok(self.renderer.samples());
                }
                T::Timeout | T::Occluded => return Ok(self.renderer.samples()),
                T::Validation => return Err(JsError::new("surface validation error")),
            };
            let mut enc = self.ctx.device.create_command_encoder(&Default::default());
            let view = frame.texture.create_view(&Default::default());
            self.renderer.present(&mut enc, &view);
            self.ctx.queue.submit([enc.finish()]);
            self.ctx.queue.present(frame);
            if let Some(e) = self.ctx.take_errors().into_iter().next() {
                return Err(JsError::new(&e));
            }
            Ok(self.renderer.samples())
        }

        /// Read back the accumulation buffer and return the mean linear RGB of
        /// pixel `(x, y)`. Used by tests to verify the GPU result independently
        /// of canvas compositing.
        #[wasm_bindgen(js_name = readPixel)]
        pub async fn read_pixel(&self, x: u32, y: u32) -> Result<Vec<f32>, JsError> {
            let s = *self.renderer.settings();
            if x >= s.width || y >= s.height {
                return Err(JsError::new("pixel out of range"));
            }
            let accum = self.renderer.read_accum(&self.ctx).await.map_err(js_err)?;
            let p = accum[(y * s.width + x) as usize];
            let n = p[3].max(1.0);
            Ok(vec![p[0] / n, p[1] / n, p[2] / n, p[3]])
        }

        /// Mean linear RGB over the `w × h` region at `(x, y)` (one readback).
        /// Averaging many pixels makes low-sample checks meaningful.
        #[wasm_bindgen(js_name = readRegionMean)]
        pub async fn read_region_mean(
            &self,
            x: u32,
            y: u32,
            w: u32,
            h: u32,
        ) -> Result<Vec<f32>, JsError> {
            let s = *self.renderer.settings();
            if w == 0 || h == 0 || x + w > s.width || y + h > s.height {
                return Err(JsError::new("region out of range"));
            }
            let accum = self.renderer.read_accum(&self.ctx).await.map_err(js_err)?;
            let mut sum = [0.0f64; 3];
            for j in y..y + h {
                for i in x..x + w {
                    let p = accum[(j * s.width + i) as usize];
                    let n = p[3].max(1.0) as f64;
                    for c in 0..3 {
                        sum[c] += p[c] as f64 / n;
                    }
                }
            }
            let n = (w * h) as f64;
            Ok(vec![
                (sum[0] / n) as f32,
                (sum[1] / n) as f32,
                (sum[2] / n) as f32,
            ])
        }

        /// Zero the GPU ray counters (only for engines created with counting, mode + 16).
        #[wasm_bindgen(js_name = clearRayCounts)]
        pub fn clear_ray_counts(&self) {
            self.renderer.clear_ray_counts(&self.ctx);
        }

        /// Scene intersection queries since `clearRayCounts` (counting engines only).
        #[wasm_bindgen(js_name = rayCount)]
        pub async fn ray_count(&self) -> Result<f64, JsError> {
            let n = self.renderer.ray_count(&self.ctx).await.map_err(js_err)?;
            Ok(n as f64)
        }

        /// Time one sample pass by pass: wavefront passes in mode 3, one pass per
        /// tile in the megakernel modes. Returns one line per pass: "<label> <ms> ms".
        /// Needs timestamp-query support.
        #[wasm_bindgen(js_name = timeSample)]
        pub async fn time_sample(&mut self) -> Result<String, JsError> {
            let rows = self.renderer.time_sample(&self.ctx).await.map_err(js_err)?;
            Ok(rows
                .iter()
                .map(|(name, ms)| format!("{name} {ms:.4} ms"))
                .collect::<Vec<_>>()
                .join("\n"))
        }

        /// Time one megakernel sample split into `split` × `split` sub-passes per
        /// tile. Returns one line per sub-pass: "<label> <ms> ms".
        #[wasm_bindgen(js_name = timeSampleSplit)]
        pub async fn time_sample_split(&mut self, split: u32) -> Result<String, JsError> {
            let rows = self
                .renderer
                .time_megakernel_split(&self.ctx, split)
                .await
                .map_err(js_err)?;
            Ok(rows
                .iter()
                .map(|(name, ms)| format!("{name} {ms:.4} ms"))
                .collect::<Vec<_>>()
                .join("\n"))
        }

        /// Image width in pixels (the canvas size at creation).
        #[wasm_bindgen(getter)]
        pub fn width(&self) -> u32 {
            self.renderer.settings().width
        }

        /// Image height in pixels.
        #[wasm_bindgen(getter)]
        pub fn height(&self) -> u32 {
            self.renderer.settings().height
        }

        /// Camera as 10 numbers: eye xyz, target xyz, up xyz, vertical field of view (degrees).
        pub fn camera(&self) -> Vec<f32> {
            let c = self.renderer.camera();
            let mut v = Vec::with_capacity(10);
            v.extend_from_slice(&c.origin);
            v.extend_from_slice(&c.target);
            v.extend_from_slice(&c.up);
            v.push(c.vfov_deg);
            v
        }

        /// Set the camera from 10 numbers (as returned by `camera()`) and restart accumulation.
        #[wasm_bindgen(js_name = setCamera)]
        pub fn set_camera(&mut self, v: Vec<f32>) -> Result<(), JsError> {
            if v.len() != 10 || v.iter().any(|x| !x.is_finite()) {
                return Err(JsError::new(
                    "camera needs 10 finite numbers: eye, target, up, fov",
                ));
            }
            let c = Camera {
                origin: [v[0], v[1], v[2]],
                target: [v[3], v[4], v[5]],
                up: [v[6], v[7], v[8]],
                vfov_deg: v[9].clamp(1.0, 170.0),
            };
            let d = [
                c.target[0] - c.origin[0],
                c.target[1] - c.origin[1],
                c.target[2] - c.origin[2],
            ];
            let cr = [
                d[1] * c.up[2] - d[2] * c.up[1],
                d[2] * c.up[0] - d[0] * c.up[2],
                d[0] * c.up[1] - d[1] * c.up[0],
            ];
            if cr.iter().map(|x| x * x).sum::<f32>() < 1e-12 {
                return Err(JsError::new(
                    "camera: eye equals target, or up is parallel to the view",
                ));
            }
            self.renderer.set_camera(&self.ctx, c);
            Ok(())
        }

        /// Thin lens for depth of field: `radius` is the aperture radius in scene units (0 is a
        /// pinhole, everything in focus) and `focus` the focus distance from the eye (0 focuses
        /// on the camera target). Restarts accumulation.
        #[wasm_bindgen(js_name = setLens)]
        pub fn set_lens(&mut self, radius: f32, focus: f32) -> Result<(), JsError> {
            if !(radius.is_finite() && radius >= 0.0 && focus.is_finite() && focus >= 0.0) {
                return Err(JsError::new(
                    "lens radius and focus must be finite and non-negative",
                ));
            }
            self.renderer.set_lens(
                &self.ctx,
                glint_core::Lens {
                    radius,
                    focus_dist: focus,
                },
            );
            Ok(())
        }

        /// Bounce limit (restarts accumulation).
        #[wasm_bindgen(js_name = setMaxBounces)]
        pub fn set_max_bounces(&mut self, n: u32) {
            self.renderer.set_max_bounces(n);
        }

        /// Constant environment radiance, linear RGB (restarts accumulation).
        #[wasm_bindgen(js_name = setEnvironment)]
        pub fn set_environment(&mut self, r: f32, g: f32, b: f32) {
            self.renderer
                .set_environment([r.max(0.0), g.max(0.0), b.max(0.0)]);
        }

        /// Display exposure (linear scale) and tone map (ACES or clamp). Does not restart.
        #[wasm_bindgen(js_name = setDisplay)]
        pub fn set_display(&self, exposure: f32, aces: bool) {
            self.renderer.set_display(
                &self.ctx,
                DisplaySettings {
                    exposure: exposure.max(0.0),
                    aces,
                },
            );
        }

        /// Mean linear RGB of every pixel, row-major from the top-left (3 floats per pixel).
        #[wasm_bindgen(js_name = readImage)]
        pub async fn read_image(&self) -> Result<Vec<f32>, JsError> {
            self.renderer.read_image(&self.ctx).await.map_err(js_err)
        }

        /// Denoised linear RGB (engines created with mode bit 128, à-trous; or 256, neural).
        #[wasm_bindgen(js_name = readDenoised)]
        pub async fn read_denoised(&self) -> Result<Vec<f32>, JsError> {
            let o = self.renderer.options();
            if !o.denoise {
                return Err(JsError::new(
                    "denoising was not enabled when the engine was created",
                ));
            }
            let r = if o.denoise_neural {
                self.renderer.denoised_neural(&self.ctx).await
            } else {
                self.renderer.denoised(&self.ctx).await
            };
            r.map_err(js_err)
        }

        /// Frames submitted by `frame()` that the GPU has not finished yet. The render loop
        /// submits only when this is small, so the GPU queue (and the latency of readbacks and
        /// camera moves) stays bounded on slow GPUs.
        #[wasm_bindgen(getter, js_name = framesInFlight)]
        pub fn frames_in_flight(&self) -> u32 {
            self.submitted
                .wrapping_sub(self.completed.load(std::sync::atomic::Ordering::Relaxed))
        }

        /// Samples accumulated so far.
        #[wasm_bindgen(getter)]
        pub fn samples(&self) -> u32 {
            self.renderer.samples()
        }

        /// Restart progressive accumulation.
        pub fn reset(&mut self) {
            self.renderer.reset();
        }

        /// Whether the GPU device has been lost (recreate the instance).
        #[wasm_bindgen(js_name = isLost)]
        pub fn is_lost(&self) -> bool {
            self.ctx.is_lost()
        }

        /// Destroy the device to exercise the recovery path.
        #[wasm_bindgen(js_name = simulateDeviceLoss)]
        pub fn simulate_device_loss(&self) {
            self.ctx.destroy();
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use web::*;
