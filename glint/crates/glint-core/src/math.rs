//! Minimal `[f32; 3]` vector helpers (kept dependency-free and `const`-friendly
//! so scene builders, the BVH and CPU reference intersection share one set).

/// 3-vector of `f32`.
pub type Vec3 = [f32; 3];

/// `a + b`.
#[inline]
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
/// `a - b`.
#[inline]
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
/// `a * s`.
#[inline]
pub fn scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
/// Dot product.
#[inline]
pub fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
/// Cross product.
#[inline]
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
/// Euclidean length.
#[inline]
pub fn length(a: Vec3) -> f32 {
    dot(a, a).sqrt()
}
/// Unit vector (no zero-length guard: callers pass non-degenerate input).
#[inline]
pub fn normalize(a: Vec3) -> Vec3 {
    scale(a, 1.0 / length(a))
}
