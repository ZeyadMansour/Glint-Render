//! CPU/GPU struct layout tests (brief §10): every `#[repr(C)]` struct in
//! `glint_core::gpu_types` must have exactly the size and member offsets naga
//! computes for its WGSL twin.
#![cfg(not(target_arch = "wasm32"))]

use glint_core::gpu_types::*;
use glint_core::settings::{IMAGE_WORKGROUP_SIZE, LINEAR_WORKGROUP_SIZE};
use glint_shaders::{Defines, preprocess, validate};
use std::mem::{offset_of, size_of};

/// One shared struct: WGSL name, Rust size, Rust member offsets in WGSL order.
struct Shared {
    name: &'static str,
    size: usize,
    offsets: Vec<usize>,
}

fn shared_structs() -> Vec<Shared> {
    vec![
        Shared {
            name: "FrameUniforms",
            size: size_of::<FrameUniforms>(),
            offsets: vec![
                offset_of!(FrameUniforms, width),
                offset_of!(FrameUniforms, height),
                offset_of!(FrameUniforms, frame_index),
                offset_of!(FrameUniforms, seed),
            ],
        },
        Shared {
            name: "HashParams",
            size: size_of::<HashParams>(),
            offsets: vec![
                offset_of!(HashParams, count),
                offset_of!(HashParams, seed),
                offset_of!(HashParams, offset),
                offset_of!(HashParams, _pad),
            ],
        },
        Shared {
            name: "CameraUniforms",
            size: size_of::<CameraUniforms>(),
            offsets: vec![
                offset_of!(CameraUniforms, origin),
                offset_of!(CameraUniforms, tan_half_fov),
                offset_of!(CameraUniforms, right),
                offset_of!(CameraUniforms, aspect),
                offset_of!(CameraUniforms, up),
                offset_of!(CameraUniforms, lens_radius),
                offset_of!(CameraUniforms, forward),
                offset_of!(CameraUniforms, focus_dist),
            ],
        },
        Shared {
            name: "PathParams",
            size: size_of::<PathParams>(),
            offsets: vec![
                offset_of!(PathParams, width),
                offset_of!(PathParams, height),
                offset_of!(PathParams, frame_index),
                offset_of!(PathParams, seed),
                offset_of!(PathParams, tile_x),
                offset_of!(PathParams, tile_y),
                offset_of!(PathParams, tile_w),
                offset_of!(PathParams, tile_h),
                offset_of!(PathParams, max_bounces),
                offset_of!(PathParams, rr_start_bounce),
                offset_of!(PathParams, sphere_count),
                offset_of!(PathParams, tri_count),
                offset_of!(PathParams, env),
                offset_of!(PathParams, flags),
                offset_of!(PathParams, emitter_count),
                offset_of!(PathParams, light_area),
                offset_of!(PathParams, env_prob),
                offset_of!(PathParams, _p1),
            ],
        },
        Shared {
            name: "GpuBvhNode",
            size: size_of::<GpuBvhNode>(),
            offsets: vec![
                offset_of!(GpuBvhNode, bmin),
                offset_of!(GpuBvhNode, left_first),
                offset_of!(GpuBvhNode, bmax),
                offset_of!(GpuBvhNode, count),
            ],
        },
        Shared {
            name: "GpuTriangle",
            size: size_of::<GpuTriangle>(),
            offsets: vec![
                offset_of!(GpuTriangle, v0),
                offset_of!(GpuTriangle, material),
                offset_of!(GpuTriangle, e1),
                offset_of!(GpuTriangle, _p0),
                offset_of!(GpuTriangle, e2),
                offset_of!(GpuTriangle, _p1),
            ],
        },
        Shared {
            name: "GpuMaterial",
            size: size_of::<GpuMaterial>(),
            offsets: vec![
                offset_of!(GpuMaterial, albedo),
                offset_of!(GpuMaterial, metallic),
                offset_of!(GpuMaterial, emission),
                offset_of!(GpuMaterial, roughness),
                offset_of!(GpuMaterial, specular),
                offset_of!(GpuMaterial, base_tex),
                offset_of!(GpuMaterial, mr_tex),
                offset_of!(GpuMaterial, normal_tex),
                offset_of!(GpuMaterial, emissive_tex),
                offset_of!(GpuMaterial, ior),
                offset_of!(GpuMaterial, transmission),
                offset_of!(GpuMaterial, cauchy_b),
            ],
        },
        Shared {
            name: "VertexAttr",
            size: size_of::<VertexAttr>(),
            offsets: vec![
                offset_of!(VertexAttr, n),
                offset_of!(VertexAttr, u),
                offset_of!(VertexAttr, v),
                offset_of!(VertexAttr, _p),
                offset_of!(VertexAttr, tan),
            ],
        },
        Shared {
            name: "GpuEmitter",
            size: size_of::<GpuEmitter>(),
            offsets: vec![
                offset_of!(GpuEmitter, tri),
                offset_of!(GpuEmitter, area),
                offset_of!(GpuEmitter, cdf),
                offset_of!(GpuEmitter, _p0),
            ],
        },
    ]
}

#[test]
fn rust_and_wgsl_layouts_match() {
    let defines = Defines::with_engine_constants(IMAGE_WORKGROUP_SIZE, LINEAR_WORKGROUP_SIZE);
    let modules: Vec<naga::Module> = glint_shaders::kernel_files()
        .map(|k| validate(&preprocess(k, &defines).unwrap()).unwrap())
        .collect();

    for s in shared_structs() {
        let (module, handle, ty) = modules
            .iter()
            .find_map(|m| {
                m.types
                    .iter()
                    .find(|(_, t)| t.name.as_deref() == Some(s.name))
                    .map(|(h, t)| (m, h, t))
            })
            .unwrap_or_else(|| panic!("WGSL struct {} not found in any kernel", s.name));
        let naga::TypeInner::Struct { members, span } = &ty.inner else {
            panic!("{} is not a struct", s.name);
        };
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        assert_eq!(*span as usize, s.size, "{}: size mismatch", s.name);
        assert_eq!(
            layouter[handle].size as usize, s.size,
            "{}: layout size",
            s.name
        );
        let wgsl: Vec<usize> = members.iter().map(|m| m.offset as usize).collect();
        assert_eq!(wgsl, s.offsets, "{}: member offsets mismatch", s.name);
    }
}

/// The WGSL texture size must match the Rust constant used for uploads.
#[test]
fn wgsl_texture_size_matches_rust() {
    let src = glint_shaders::raw("common/trace.wgsl").unwrap();
    let want = format!(
        "const TEXTURE_SIZE: u32 = {}u;",
        glint_core::settings::TEXTURE_SIZE_PX
    );
    assert!(src.contains(&want), "trace.wgsl must declare `{want}`");
}
