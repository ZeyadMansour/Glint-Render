//! GPU integration tests. They need an adapter: on machines without one they
//! are skipped with a message, unless `GLINT_REQUIRE_GPU=1` (set in CI, which
//! uses Mesa lavapipe), in which case a missing adapter fails the test.

use glint_core::RenderSettings;
use glint_gpu::{ContextOptions, GpuContext, GpuError, hello::HelloRenderer, selftest};

fn ctx() -> Option<GpuContext> {
    let opts = ContextOptions {
        allow_software: true,
        ..Default::default()
    };
    match pollster::block_on(GpuContext::new(&opts)) {
        Ok(c) => Some(c),
        Err(e) if std::env::var("GLINT_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("skipping GPU test: {e}");
            None
        }
        Err(e) => panic!("GLINT_REQUIRE_GPU=1 but no adapter: {e}"),
    }
}

#[test]
fn hash_kernel_matches_cpu_single_dispatch() {
    let Some(ctx) = ctx() else { return };
    let r = pollster::block_on(selftest::run_hash_selftest(&ctx, 100_000, 7)).unwrap();
    assert!(r.passed(), "{r:?}");
    assert_eq!(r.dispatches, 1);
}

#[test]
fn hash_kernel_matches_cpu_chunked_dispatch() {
    let Some(ctx) = ctx() else { return };
    // 10_000 values / 64 per group = 157 groups; cap 16 => 10 chunks.
    let r =
        pollster::block_on(selftest::run_hash_selftest_with_limit(&ctx, 10_000, 99, 16)).unwrap();
    assert!(r.passed(), "{r:?}");
    assert_eq!(r.dispatches, 10);
}

#[test]
fn hello_accumulates_and_is_deterministic() {
    let Some(ctx) = ctx() else { return };
    let settings = RenderSettings {
        width: 64,
        height: 48,
        seed: 1,
    };
    let render = || {
        let mut r = pollster::block_on(HelloRenderer::new(&ctx, settings, None)).unwrap();
        r.render_samples(&ctx, 8);
        assert_eq!(r.samples(), 8);
        pollster::block_on(r.read_accum(&ctx)).unwrap()
    };
    let a = render();
    assert!(a.iter().all(|p| p[3] == 8.0), "every pixel has 8 samples");
    // Centre pixel is inside the triangle: bright, mixed colour.
    let c = a[(24 * 64 + 32) as usize];
    assert!(
        c[0] / 8.0 > 0.2 && c[1] / 8.0 > 0.2 && c[2] / 8.0 > 0.2,
        "{c:?}"
    );
    // Top-left corner is background: dim.
    let bg = a[0];
    assert!(bg[0] / 8.0 < 0.2, "{bg:?}");
    // Determinism: same seed, same image, bit for bit.
    let b = render();
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&a),
        bytemuck::cast_slice::<_, u8>(&b)
    );
}

#[test]
fn reset_restarts_accumulation() {
    let Some(ctx) = ctx() else { return };
    let settings = RenderSettings {
        width: 16,
        height: 16,
        seed: 3,
    };
    let mut r = pollster::block_on(HelloRenderer::new(&ctx, settings, None)).unwrap();
    r.render_samples(&ctx, 5);
    r.reset();
    r.render_samples(&ctx, 2);
    let a = pollster::block_on(r.read_accum(&ctx)).unwrap();
    assert!(a.iter().all(|p| p[3] == 2.0));
}

#[test]
fn invalid_shader_is_reported_not_panicked() {
    let Some(ctx) = ctx() else { return };
    let res = pollster::block_on(ctx.scoped(|d| {
        d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bad"),
            source: wgpu::ShaderSource::Wgsl("fn main( {".into()),
        })
    }));
    assert!(matches!(res, Err(GpuError::Validation(_))), "{res:?}");
    assert!(
        ctx.take_errors().is_empty(),
        "error must be captured by the scope"
    );
}

#[test]
fn device_loss_is_detected() {
    let Some(ctx) = ctx() else { return };
    ctx.destroy();
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    assert!(ctx.is_lost());
    let r = pollster::block_on(selftest::run_hash_selftest(&ctx, 16, 0));
    assert!(matches!(r, Err(GpuError::DeviceLost(_))), "{r:?}");
}
