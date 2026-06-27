/// AVM2 JIT Compiler — Ruffle v0.3.0 compatible
///
/// Architecture:
///   Interpreter (existing) → Profiler (this step) → SSA IR → Backend (Cranelift / Wasm)
///
/// Bước 1 này chỉ thêm tầng Profiling & Hotspot Detection.
/// Các bước sau sẽ dùng dữ liệu này để kích hoạt biên dịch JIT.

pub mod profiler;

// Sẽ được thêm ở các bước tiếp theo:
// pub mod ir;
// pub mod backend;

pub use profiler::{JitProfiler, MethodProfile, HotspotStatus};

/// Ngưỡng mặc định để một method được coi là "hot" và đủ điều kiện JIT.
///
/// Giá trị này cân bằng giữa:
/// - Quá thấp  → JIT compile quá nhiều → overhead lớn, lãng phí
/// - Quá cao   → JIT compile quá ít    → không tận dụng được speedup
///
/// Flash Player dùng khoảng 1000–5000; chúng ta dùng 1000 làm mặc định.
pub const DEFAULT_JIT_THRESHOLD: u32 = 1_000;

/// Số lần gọi tối đa lưu trong vòng tròn (circular call history) để
/// phát hiện "cold path" sau khi đã JIT compile.
pub const CALL_HISTORY_WINDOW: usize = 64;
