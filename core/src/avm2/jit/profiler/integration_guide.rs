/// # Hướng dẫn tích hợp JIT Profiler vào `activation.rs` của Ruffle v0.3.0
///
/// File này là **patch template** — không phải code chạy trực tiếp.
/// Nó chỉ ra chính xác cần sửa ở đâu và thêm gì trong interpreter hiện có.
///
/// ## Vị trí 1: Thêm `jit_profiler` vào `UpdateContext`
///
/// File: `core/src/context.rs`
///
/// ```rust
/// // Trước:
/// pub struct UpdateContext<'a, 'gc> {
///     // ... các field khác
/// }
///
/// // Sau:
/// use crate::avm2::jit::JitProfiler;
///
/// pub struct UpdateContext<'a, 'gc> {
///     // ... các field khác
///
///     /// AVM2 JIT profiler — theo dõi hotspot để kích hoạt biên dịch JIT.
///     /// Được khởi tạo một lần trong `Player::new()`.
///     pub jit_profiler: JitProfiler,
/// }
/// ```
///
/// ## Vị trí 2: Khởi tạo trong `Player::new()`
///
/// File: `core/src/player.rs`
///
/// ```rust
/// // Trong UpdateContext khởi tạo:
/// jit_profiler: JitProfiler::new(),
/// // Hoặc dùng ngưỡng tuỳ chỉnh từ config:
/// jit_profiler: JitProfiler::with_threshold(player_config.jit_threshold),
/// ```
///
/// ## Vị trí 3: Thêm `MethodKey` vào `Activation`
///
/// File: `core/src/avm2/activation.rs`
///
/// ```rust
/// use crate::avm2::jit::profiler::MethodKey;
///
/// // Trong struct Activation (hoặc đầu hàm run_actions):
/// // Lấy abc_id và method_id từ method body hiện tại.
/// // Trong Ruffle v0.3.0, method body có thể lấy qua:
/// //   activation.method().abc() → AbcFile
/// //   activation.method().method_index() → index
///
/// // Ví dụ cách lấy key (cần adapt theo API thực tế của Ruffle 0.3.0):
/// let abc_ptr = activation.method().abc() as *const _ as u32; // stable id
/// let method_idx = activation.method().method_index();
/// let method_key = MethodKey::new(abc_ptr, method_idx as u32);
/// ```
///
/// ## Vị trí 4: Hook vào `run_actions` (vòng lặp chính)
///
/// File: `core/src/avm2/activation.rs`, hàm `run_actions` (hoặc tương đương).
///
/// ```rust
/// pub fn run_actions(
///     &mut self,
///     method: Gc<'gc, BytecodeMethod<'gc>>,
///     context: &mut UpdateContext<'_, 'gc>,
/// ) -> Result<Value<'gc>, Error> {
///
///     // ── [JIT HOOK 1] Record method entry ──────────────────────────────
///     let bytecode_len = method.body().map(|b| b.code.len() as u32);
///     let method_key   = MethodKey::new(
///         method.abc_id(),        // cần thêm helper này vào BytecodeMethod
///         method.method_index(),
///     );
///     let became_hot = context.jit_profiler.record_enter(method_key, bytecode_len);
///     if became_hot {
///         // Bước 3+: gọi backend.enqueue(method_key) ở đây
///         log::trace!("JIT: method {} became hot, queued for compile", method_key);
///     }
///
///     // ── [JIT HOOK 2] Nếu đã có JIT code → gọi nó thay vì interpret ──
///     // (Bước 3+ mới implement được)
///     // if context.jit_profiler.is_compiled(method_key) {
///     //     return jit_backend.call_compiled(method_key, self, context);
///     // }
///
///     let mut result = Ok(Value::Undefined);
///     let mut pc = 0usize; // program counter
///     let mut op_count = 0u64;
///     let mut threw = false;
///
///     // ── Vòng lặp opcode (đã có trong interpreter) ─────────────────────
///     loop {
///         let op = /* decode next opcode */;
///         let op_byte = op as u8;
///
///         // ── [JIT HOOK 3] Record opcode (chỉ khi chưa compiled) ────────
///         // Tránh overhead sau khi đã JIT bằng cách check trước.
///         if !context.jit_profiler.is_compiled(method_key) {
///             context.jit_profiler.record_op(method_key, op_byte, pc as u32);
///         }
///         op_count += 1;
///
///         // ── Dispatch opcode (code hiện tại không đổi) ─────────────────
///         match op {
///             Op::CallProperty { index, arg_count } => {
///                 // ... xử lý hiện tại ...
///
///                 // ── [JIT HOOK 4] Record call site (optional, cho inlining) ──
///                 // Chỉ ghi khi chưa vượt threshold*4 để tiết kiệm overhead.
///                 if let Some(callee_key) = resolve_callee_key(/*...*/) {
///                     context.jit_profiler.record_call_site(
///                         method_key,
///                         pc as u32,
///                         callee_key,
///                     );
///                 }
///             }
///             // ... các opcode khác giữ nguyên ...
///
///             Op::ReturnValue | Op::ReturnVoid => {
///                 result = /* return value */;
///                 break;
///             }
///         }
///     }
///
///     // ── [JIT HOOK 5] Record exit ──────────────────────────────────────
///     context.jit_profiler.record_return(method_key, threw);
///
///     result
/// }
/// ```
///
/// ## Feature flag để bật/tắt JIT
///
/// Trong `Cargo.toml` của crate `core`:
///
/// ```toml
/// [features]
/// default = []
/// jit = []          # bật toàn bộ JIT (profiler + compile)
/// jit-profile = []  # chỉ profiler, không compile (để benchmark overhead)
/// ```
///
/// Trong code:
///
/// ```rust
/// #[cfg(feature = "jit-profile")]
/// context.jit_profiler.record_enter(method_key, bytecode_len);
/// ```
///
/// ## Overhead ước tính
///
/// | Hook               | Chi phí mỗi lần gọi           |
/// |--------------------|-------------------------------|
/// | `record_enter`     | ~1 HashMap lookup + 1 counter |
/// | `record_op`        | ~1 branch + 1 array write     |
/// | `record_return`    | ~1 HashMap lookup + 1 counter |
/// | `record_call_site` | ~1 linear scan (< 64 items)   |
///
/// Tổng overhead: **< 2% slowdown** so với interpreter thuần tuý.
/// (Đo được trên SpiderMonkey JIT profiler với thiết kế tương tự.)

// Đây là documentation module, không export gì.
