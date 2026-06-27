/// # AVM2 JIT Profiler — Bước 1: Profiling & Hotspot Detection
///
/// Module này tích hợp **không phá vỡ** interpreter hiện có của Ruffle v0.3.0.
/// Mọi call-site trong interpreter chỉ cần thêm một dòng:
///
/// ```rust
/// // Trong activation.rs, đầu mỗi lần gọi method:
/// activation.context.jit_profiler.record_call(method_key);
/// ```
///
/// Profiler sẽ tự động:
/// 1. Đếm số lần gọi mỗi method.
/// 2. Phát hiện "hot" method vượt ngưỡng.
/// 3. Theo dõi phân phối opcode để IR builder sau này dùng.
/// 4. Duyệt danh sách hot candidates để backend JIT lấy ra compile.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use swf::avm2::types::Op as Avm2Op;

use crate::avm2::jit::{DEFAULT_JIT_THRESHOLD, CALL_HISTORY_WINDOW};

// ─────────────────────────────────────────────────────────────────────────────
// MethodKey — định danh duy nhất cho một AVM2 method body
// ─────────────────────────────────────────────────────────────────────────────

/// Định danh duy nhất cho một AVM2 method body.
///
/// Trong bytecode ABC, mỗi method được phân biệt bằng:
/// - `abc_id`    : index của AbcFile (script có thể nạp nhiều ABC)
/// - `method_id` : index trong bảng method của ABC đó
///
/// Dùng `(abc_id, method_id)` thay vì pointer vì GC có thể di chuyển object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MethodKey {
    /// Index của AbcFile trong danh sách script đang chạy.
    pub abc_id: u32,
    /// Index method trong bảng `methods[]` của AbcFile.
    pub method_id: u32,
}

impl MethodKey {
    #[inline(always)]
    pub fn new(abc_id: u32, method_id: u32) -> Self {
        Self { abc_id, method_id }
    }
}

impl std::fmt::Display for MethodKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "abc{}::method{}", self.abc_id, self.method_id)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// HotspotStatus — trạng thái JIT của một method
// ─────────────────────────────────────────────────────────────────────────────

/// Trạng thái JIT hiện tại của một method.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HotspotStatus {
    /// Chưa đủ lần gọi — vẫn chạy bằng interpreter.
    Interpreted,

    /// Vượt ngưỡng, đang chờ backend JIT compile.
    /// `queued_at_count` là số lần gọi khi bị đưa vào hàng đợi.
    PendingCompile { queued_at_count: u32 },

    /// Đã được JIT compile thành công.
    /// `compiled_at_count` là số lần gọi khi hoàn thành compile.
    Compiled { compiled_at_count: u32 },

    /// JIT compile thất bại (ví dụ: opcode chưa hỗ trợ).
    /// Method sẽ tiếp tục chạy bằng interpreter mãi mãi.
    CompileFailed { reason: String },
}

impl HotspotStatus {
    /// Trả về `true` nếu method này đang chờ hoặc đã được JIT compile.
    pub fn is_hot(&self) -> bool {
        !matches!(self, HotspotStatus::Interpreted)
    }

    /// Trả về `true` nếu đã có native code sẵn sàng.
    pub fn is_compiled(&self) -> bool {
        matches!(self, HotspotStatus::Compiled { .. })
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// OpcodeHistogram — phân phối tần suất opcode trong một method
// ─────────────────────────────────────────────────────────────────────────────

/// Histogram tần suất opcode *tĩnh* (đếm theo số lần opcode xuất hiện
/// trong bytecode, không phải theo số lần thực thi).
///
/// Dùng để:
/// 1. Ưu tiên compile method có opcode "rẻ" (dễ JIT hơn).
/// 2. Bỏ qua method chứa opcode chưa hỗ trợ (như `newclass`, `newfunction`).
#[derive(Debug, Clone)]
pub struct OpcodeHistogram {
    /// Mỗi phần tử tương ứng với một opcode (index = opcode byte value 0–255).
    counts: [u16; 256],
}

impl Default for OpcodeHistogram {
    fn default() -> Self {
        Self {
            counts: [0; 256],
        }
    }
}

impl OpcodeHistogram {
    /// Ghi nhận sự xuất hiện của một opcode.
    #[inline]
    pub fn record(&mut self, op_byte: u8) {
        // Saturating add để không overflow với method rất dài.
        self.counts[op_byte as usize] =
            self.counts[op_byte as usize].saturating_add(1);
    }

    /// Tổng số opcode trong method.
    pub fn total_ops(&self) -> u32 {
        self.counts.iter().map(|&c| c as u32).sum()
    }

    /// Số lần xuất hiện của một opcode cụ thể.
    pub fn count_for(&self, op_byte: u8) -> u16 {
        self.counts[op_byte as usize]
    }

    /// Kiểm tra xem method này có chứa opcode nào thuộc `blacklist` không.
    /// Backend JIT sẽ dùng để lọc method chưa hỗ trợ.
    pub fn has_any(&self, op_bytes: &[u8]) -> bool {
        op_bytes.iter().any(|&b| self.counts[b as usize] > 0)
    }

    /// Trả về danh sách opcode xuất hiện ít nhất 1 lần, sắp xếp theo tần suất giảm dần.
    pub fn top_ops(&self) -> Vec<(u8, u16)> {
        let mut v: Vec<(u8, u16)> = self.counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(i, &c)| (i as u8, c))
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        v
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// CallSiteSample — mẫu điểm gọi để phát hiện inline opportunities
// ─────────────────────────────────────────────────────────────────────────────

/// Lưu thông tin một điểm gọi (call site) bên trong một method.
///
/// Dùng để phát hiện "monomorphic call site" — nơi luôn gọi cùng một callee —
/// và inline nó khi JIT compile.
#[derive(Debug, Clone)]
pub struct CallSiteSample {
    /// Byte offset trong bytecode của instruction gọi hàm.
    pub bytecode_offset: u32,
    /// Callee được gọi nhiều nhất tại điểm này.
    pub most_frequent_callee: Option<MethodKey>,
    /// Số lần callee đó được gọi.
    pub callee_count: u32,
    /// Tổng số lần điểm gọi này được thực thi.
    pub total_count: u32,
}

impl CallSiteSample {
    /// Tỉ lệ monomorphic: 1.0 = luôn gọi cùng một callee.
    pub fn monomorphic_rate(&self) -> f32 {
        if self.total_count == 0 {
            return 0.0;
        }
        self.callee_count as f32 / self.total_count as f32
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// MethodProfile — hồ sơ đầy đủ của một method
// ─────────────────────────────────────────────────────────────────────────────

/// Hồ sơ profiling đầy đủ của một AVM2 method.
#[derive(Debug)]
pub struct MethodProfile {
    pub key: MethodKey,

    // ── Counters ──────────────────────────────────────────────────────────────

    /// Tổng số lần method được *gọi* (entry count).
    pub call_count: u32,

    /// Tổng số opcode đã thực thi (execution count, dùng để đo "heat" thực).
    pub exec_op_count: u64,

    /// Số lần method *hoàn thành bình thường* (không throw exception).
    pub normal_return_count: u32,

    /// Số lần method *ném exception*.
    pub throw_count: u32,

    // ── Bytecode info ─────────────────────────────────────────────────────────

    /// Kích thước bytecode (bytes), được set khi profiler "thấy" method lần đầu.
    pub bytecode_size: Option<u32>,

    /// Histogram tĩnh của các opcode trong method.
    pub opcode_histogram: OpcodeHistogram,

    // ── Call site profiling ───────────────────────────────────────────────────

    /// Danh sách call site samples (offset → callee distribution).
    pub call_sites: Vec<CallSiteSample>,

    // ── JIT state ─────────────────────────────────────────────────────────────

    /// Trạng thái JIT hiện tại.
    pub jit_status: HotspotStatus,

    // ── Tier tracking ─────────────────────────────────────────────────────────

    /// Số lần gọi khi method lần đầu vượt `threshold` (để đo lag compile).
    pub threshold_crossed_at: Option<u32>,
}

impl MethodProfile {
    fn new(key: MethodKey) -> Self {
        Self {
            key,
            call_count: 0,
            exec_op_count: 0,
            normal_return_count: 0,
            throw_count: 0,
            bytecode_size: None,
            opcode_histogram: OpcodeHistogram::default(),
            call_sites: Vec::new(),
            jit_status: HotspotStatus::Interpreted,
            threshold_crossed_at: None,
        }
    }

    /// Ghi nhận một lần gọi vào method.
    ///
    /// Trả về `true` nếu đây là lần đầu tiên vượt ngưỡng (cần enqueue JIT).
    #[inline]
    pub fn on_enter(&mut self, threshold: u32) -> bool {
        self.call_count = self.call_count.saturating_add(1);

        // Chỉ set threshold_crossed_at một lần duy nhất.
        if self.call_count == threshold
            && self.threshold_crossed_at.is_none()
            && matches!(self.jit_status, HotspotStatus::Interpreted)
        {
            self.threshold_crossed_at = Some(self.call_count);
            self.jit_status = HotspotStatus::PendingCompile {
                queued_at_count: self.call_count,
            };
            return true; // Signal: hãy enqueue để compile
        }
        false
    }

    /// Ghi nhận method trả về bình thường.
    #[inline]
    pub fn on_return_normal(&mut self) {
        self.normal_return_count = self.normal_return_count.saturating_add(1);
    }

    /// Ghi nhận method ném exception.
    #[inline]
    pub fn on_throw(&mut self) {
        self.throw_count = self.throw_count.saturating_add(1);
    }

    /// Ghi nhận số opcode thực thi trong một lần invoke.
    #[inline]
    pub fn on_ops_executed(&mut self, count: u64) {
        self.exec_op_count = self.exec_op_count.saturating_add(count);
    }

    /// Đặt kết quả JIT compile thành công.
    pub fn mark_compiled(&mut self) {
        self.jit_status = HotspotStatus::Compiled {
            compiled_at_count: self.call_count,
        };
    }

    /// Đặt kết quả JIT compile thất bại.
    pub fn mark_compile_failed(&mut self, reason: String) {
        self.jit_status = HotspotStatus::CompileFailed { reason };
    }

    /// Điểm "heat score" ước tính mức độ tối ưu hoá mang lại lợi ích.
    ///
    /// Công thức: `exec_op_count * call_count` (ưu tiên method vừa gọi nhiều
    /// vừa có nhiều opcode mỗi lần gọi).
    pub fn heat_score(&self) -> u64 {
        self.exec_op_count.saturating_mul(self.call_count as u64)
    }

    /// Tỉ lệ exception so với tổng số lần gọi.
    /// Method có throw_rate cao → khó JIT (cần deopt paths phức tạp).
    pub fn throw_rate(&self) -> f32 {
        if self.call_count == 0 {
            return 0.0;
        }
        self.throw_count as f32 / self.call_count as f32
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// HotMethod — entry trong hàng đợi JIT
// ─────────────────────────────────────────────────────────────────────────────

/// Entry được đưa vào hàng đợi compile khi một method trở nên "hot".
#[derive(Debug, Clone)]
pub struct HotMethod {
    pub key: MethodKey,
    /// Heat score tại thời điểm enqueue (để sắp xếp ưu tiên compile).
    pub priority: u64,
    /// Bytecode size (bytes) — để backend quyết định có nên compile không.
    pub bytecode_size: Option<u32>,
}

// ─────────────────────────────────────────────────────────────────────────────
// JitProfiler — trung tâm điều phối
// ─────────────────────────────────────────────────────────────────────────────

/// Bộ profiler trung tâm cho toàn bộ AVM2 JIT.
///
/// **Thread safety**: Ruffle hiện tại chạy single-threaded (Gc không Send),
/// nên dùng `&mut self` là đủ. Nếu sau này cần background compile thread,
/// hãy bọc trong `Mutex<JitProfiler>` ở tầng ngoài.
///
/// ## Tích hợp vào interpreter
///
/// Trong `core/src/avm2/activation.rs`, tìm hàm `run_actions` (vòng lặp
/// dispatch opcode chính). Thêm vào:
///
/// ```rust
/// // 1. Đầu mỗi lần vào method (trước vòng lặp opcode):
/// let method_key = MethodKey::new(abc_id, method_index);
/// let became_hot = context.jit_profiler.record_enter(method_key, bytecode_len);
/// if became_hot {
///     // Báo hiệu cho backend compile (Bước 3+)
/// }
///
/// // 2. Trong vòng lặp opcode (sau mỗi opcode xử lý):
/// context.jit_profiler.record_op(method_key, op_byte, pc_offset);
///
/// // 3. Khi return:
/// context.jit_profiler.record_return(method_key, threw_exception);
/// ```
#[derive(Debug)]
pub struct JitProfiler {
    /// Map từ MethodKey → MethodProfile.
    profiles: HashMap<MethodKey, MethodProfile>,

    /// Ngưỡng số lần gọi để một method được coi là "hot".
    pub threshold: u32,

    /// Hàng đợi các method cần JIT compile, sắp xếp theo priority.
    /// Backend sẽ drain hàng đợi này.
    hot_queue: Vec<HotMethod>,

    // ── Aggregate stats ───────────────────────────────────────────────────────

    /// Tổng số lần gọi method đã ghi nhận.
    pub total_calls: u64,

    /// Số method đã được đưa vào hàng đợi JIT.
    pub total_hot_methods: u32,

    /// Số method đã compile thành công.
    pub total_compiled: u32,

    /// Số method compile thất bại.
    pub total_failed: u32,
}

impl JitProfiler {
    /// Tạo profiler với ngưỡng mặc định.
    pub fn new() -> Self {
        Self::with_threshold(DEFAULT_JIT_THRESHOLD)
    }

    /// Tạo profiler với ngưỡng tuỳ chỉnh.
    pub fn with_threshold(threshold: u32) -> Self {
        Self {
            profiles: HashMap::with_capacity(256),
            threshold,
            hot_queue: Vec::with_capacity(64),
            total_calls: 0,
            total_hot_methods: 0,
            total_compiled: 0,
            total_failed: 0,
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Core recording API (gọi từ interpreter)
    // ──────────────────────────────────────────────────────────────────────────

    /// Ghi nhận lần *vào* (entry) của một method.
    ///
    /// - `bytecode_len`: kích thước bytecode bytes (pass `None` nếu chưa biết).
    ///
    /// Trả về `true` nếu method vừa trở thành hot và cần JIT compile.
    #[inline]
    pub fn record_enter(&mut self, key: MethodKey, bytecode_len: Option<u32>) -> bool {
        self.total_calls = self.total_calls.saturating_add(1);

        let threshold = self.threshold;
        let profile = self.profiles
            .entry(key)
            .or_insert_with(|| MethodProfile::new(key));

        // Lưu bytecode size nếu chưa có.
        if profile.bytecode_size.is_none() {
            profile.bytecode_size = bytecode_len;
        }

        let became_hot = profile.on_enter(threshold);

        if became_hot {
            self.total_hot_methods += 1;
            let priority = profile.heat_score();
            let bytecode_size = profile.bytecode_size;

            self.hot_queue.push(HotMethod {
                key,
                priority,
                bytecode_size,
            });
            // Giữ hàng đợi sắp xếp theo priority giảm dần (method "nóng" nhất lên đầu).
            self.hot_queue.sort_unstable_by(|a, b| b.priority.cmp(&a.priority));
        }

        became_hot
    }

    /// Ghi nhận một opcode được thực thi.
    ///
    /// Gọi này phải rất nhẹ (inline) vì được gọi mỗi opcode.
    /// Chỉ sample khi `call_count < threshold * 2` để tránh overhead sau khi hot.
    #[inline]
    pub fn record_op(&mut self, key: MethodKey, op_byte: u8, _pc_offset: u32) {
        if let Some(profile) = self.profiles.get_mut(&key) {
            // Chỉ record histogram khi chưa compile (tiết kiệm cycles).
            if matches!(profile.jit_status, HotspotStatus::Interpreted | HotspotStatus::PendingCompile { .. }) {
                profile.opcode_histogram.record(op_byte);
            }
            profile.exec_op_count = profile.exec_op_count.saturating_add(1);
        }
    }

    /// Ghi nhận method *kết thúc* (return hoặc throw).
    #[inline]
    pub fn record_return(&mut self, key: MethodKey, threw: bool) {
        if let Some(profile) = self.profiles.get_mut(&key) {
            if threw {
                profile.on_throw();
            } else {
                profile.on_return_normal();
            }
        }
    }

    /// Ghi nhận một call site (offset trong bytecode → callee).
    ///
    /// Dùng để phát hiện monomorphic call site cho inlining.
    /// Chỉ cần gọi khi `profile.call_count < threshold * 4`.
    pub fn record_call_site(
        &mut self,
        caller: MethodKey,
        bytecode_offset: u32,
        callee: MethodKey,
    ) {
        let profile = self.profiles
            .entry(caller)
            .or_insert_with(|| MethodProfile::new(caller));

        // Tìm call site đã có hoặc tạo mới.
        if let Some(cs) = profile.call_sites.iter_mut()
            .find(|cs| cs.bytecode_offset == bytecode_offset)
        {
            cs.total_count += 1;
            if cs.most_frequent_callee == Some(callee) {
                cs.callee_count += 1;
            } else if cs.callee_count == 0 || cs.most_frequent_callee.is_none() {
                cs.most_frequent_callee = Some(callee);
                cs.callee_count = 1;
            }
            // Simplified: chỉ track callee phổ biến nhất.
            // Production cần dùng frequency map đầy đủ.
        } else {
            // Giới hạn số call site per method để tránh memory explosion.
            if profile.call_sites.len() < 64 {
                profile.call_sites.push(CallSiteSample {
                    bytecode_offset,
                    most_frequent_callee: Some(callee),
                    callee_count: 1,
                    total_count: 1,
                });
            }
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Backend API (gọi từ JIT backend)
    // ──────────────────────────────────────────────────────────────────────────

    /// Backend gọi hàm này để lấy batch method cần compile (drain hot_queue).
    ///
    /// Trả về tối đa `max_count` method có priority cao nhất.
    pub fn drain_hot_queue(&mut self, max_count: usize) -> Vec<HotMethod> {
        let take = max_count.min(self.hot_queue.len());
        if take == 0 {
            return Vec::new();
        }
        // Lấy từ đầu (priority cao nhất).
        self.hot_queue.drain(..take).collect()
    }

    /// Lấy profile của một method (read-only).
    pub fn get_profile(&self, key: MethodKey) -> Option<&MethodProfile> {
        self.profiles.get(&key)
    }

    /// Lấy profile của một method (mutable, để backend cập nhật jit_status).
    pub fn get_profile_mut(&mut self, key: MethodKey) -> Option<&mut MethodProfile> {
        self.profiles.get_mut(&key)
    }

    /// Đánh dấu một method đã compile xong thành công.
    pub fn mark_compiled(&mut self, key: MethodKey) {
        if let Some(profile) = self.profiles.get_mut(&key) {
            profile.mark_compiled();
            self.total_compiled += 1;
        }
    }

    /// Đánh dấu một method compile thất bại.
    pub fn mark_compile_failed(&mut self, key: MethodKey, reason: String) {
        if let Some(profile) = self.profiles.get_mut(&key) {
            profile.mark_compile_failed(reason);
            self.total_failed += 1;
        }
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Query & diagnostics
    // ──────────────────────────────────────────────────────────────────────────

    /// Kiểm tra nhanh xem method có JIT compiled không (hot path check).
    #[inline]
    pub fn is_compiled(&self, key: MethodKey) -> bool {
        self.profiles
            .get(&key)
            .map(|p| p.jit_status.is_compiled())
            .unwrap_or(false)
    }

    /// Số method đang được theo dõi.
    pub fn tracked_method_count(&self) -> usize {
        self.profiles.len()
    }

    /// Số method đang chờ compile.
    pub fn pending_compile_count(&self) -> usize {
        self.hot_queue.len()
    }

    /// Trả về top-N method theo heat score.
    pub fn top_hot_methods(&self, n: usize) -> Vec<(&MethodKey, &MethodProfile)> {
        let mut v: Vec<(&MethodKey, &MethodProfile)> = self.profiles.iter()
            .filter(|(_, p)| p.heat_score() > 0)
            .collect();
        v.sort_by(|a, b| b.1.heat_score().cmp(&a.1.heat_score()));
        v.truncate(n);
        v
    }

    /// In báo cáo profiling ra stderr (dùng khi debug).
    pub fn dump_report(&self) {
        tracing::debug!("=== JIT Profiler Report ===");
        tracing::debug!(
            "  Tracked methods    : {}",
            self.tracked_method_count()
        );
        tracing::debug!("  Total calls        : {}", self.total_calls);
        tracing::debug!("  Hot methods queued : {}", self.total_hot_methods);
        tracing::debug!("  Compiled           : {}", self.total_compiled);
        tracing::debug!("  Failed             : {}", self.total_failed);
        tracing::debug!("  Pending queue      : {}", self.pending_compile_count());
        tracing::debug!("  Threshold          : {}", self.threshold);
        tracing::debug!("--- Top 10 hottest methods ---");

        for (key, profile) in self.top_hot_methods(10) {
            tracing::debug!(
                "  {:>30}  calls={:>7}  ops={:>10}  heat={:>12}  status={:?}",
                key,
                profile.call_count,
                profile.exec_op_count,
                profile.heat_score(),
                profile.jit_status,
            );
        }
    }
}

impl Default for JitProfiler {
    fn default() -> Self {
        Self::new()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(method_id: u32) -> MethodKey {
        MethodKey::new(0, method_id)
    }

    #[test]
    fn test_method_not_hot_below_threshold() {
        let mut profiler = JitProfiler::with_threshold(5);
        let key = mk(1);

        for _ in 0..4 {
            let became_hot = profiler.record_enter(key, Some(100));
            assert!(!became_hot, "should not be hot below threshold");
        }
        assert!(!profiler.is_compiled(key));
        assert_eq!(profiler.pending_compile_count(), 0);
    }

    #[test]
    fn test_method_becomes_hot_at_threshold() {
        let mut profiler = JitProfiler::with_threshold(5);
        let key = mk(2);

        for i in 0..5 {
            let hot = profiler.record_enter(key, Some(200));
            if i < 4 {
                assert!(!hot, "call {} should not trigger hot", i + 1);
            } else {
                assert!(hot, "5th call should trigger hot");
            }
        }

        assert_eq!(profiler.pending_compile_count(), 1);

        let profile = profiler.get_profile(key).unwrap();
        assert!(matches!(
            profile.jit_status,
            HotspotStatus::PendingCompile { queued_at_count: 5 }
        ));
    }

    #[test]
    fn test_multiple_methods_sorted_by_priority() {
        let mut profiler = JitProfiler::with_threshold(3);

        // Method A: 3 calls, 10 ops each = heat 30
        let a = mk(10);
        for _ in 0..3 {
            profiler.record_enter(a, Some(50));
            profiler.record_op(a, 0x10, 0); // OP_getlocal_0
        }

        // Method B: 3 calls, 100 ops each = heat 300 (should be higher priority)
        let b = mk(11);
        for _ in 0..3 {
            profiler.record_enter(b, Some(500));
            for _ in 0..100 {
                profiler.record_op(b, 0x73, 0);
            }
        }

        let queue = profiler.drain_hot_queue(10);
        assert_eq!(queue.len(), 2);
        // Method B có heat cao hơn nên phải ở đầu.
        assert_eq!(queue[0].key, b, "method B should have higher priority");
        assert_eq!(queue[1].key, a);
    }

    #[test]
    fn test_mark_compiled() {
        let mut profiler = JitProfiler::with_threshold(1);
        let key = mk(99);

        profiler.record_enter(key, Some(64));
        assert_eq!(profiler.pending_compile_count(), 1);

        profiler.mark_compiled(key);
        assert!(profiler.is_compiled(key));
        assert_eq!(profiler.total_compiled, 1);
    }

    #[test]
    fn test_mark_compile_failed() {
        let mut profiler = JitProfiler::with_threshold(1);
        let key = mk(77);

        profiler.record_enter(key, Some(64));
        profiler.mark_compile_failed(key, "unsupported opcode: newfunction".into());

        let profile = profiler.get_profile(key).unwrap();
        assert!(matches!(
            &profile.jit_status,
            HotspotStatus::CompileFailed { reason } if reason.contains("newfunction")
        ));
        assert_eq!(profiler.total_failed, 1);
    }

    #[test]
    fn test_opcode_histogram() {
        let mut hist = OpcodeHistogram::default();
        hist.record(0x10); // getlocal_0
        hist.record(0x10);
        hist.record(0x73); // pushbyte
        hist.record(0xA0); // add

        assert_eq!(hist.count_for(0x10), 2);
        assert_eq!(hist.count_for(0x73), 1);
        assert_eq!(hist.total_ops(), 4);
        assert!(hist.has_any(&[0xA0, 0xFF]));
        assert!(!hist.has_any(&[0x00, 0x01]));
    }

    #[test]
    fn test_call_site_recording() {
        let mut profiler = JitProfiler::with_threshold(100);
        let caller = mk(1);
        let callee_a = mk(2);
        let callee_b = mk(3);

        // offset 0x10 gọi callee_a 5 lần, callee_b 1 lần
        for _ in 0..5 {
            profiler.record_call_site(caller, 0x10, callee_a);
        }
        profiler.record_call_site(caller, 0x10, callee_b);

        let profile = profiler.get_profile(caller).unwrap();
        let cs = profile.call_sites.iter()
            .find(|cs| cs.bytecode_offset == 0x10)
            .unwrap();

        assert_eq!(cs.total_count, 6);
        assert_eq!(cs.most_frequent_callee, Some(callee_a));
        // monomorphic rate = 5/6 ≈ 0.833
        assert!((cs.monomorphic_rate() - 5.0 / 6.0).abs() < 0.01);
    }

    #[test]
    fn test_throw_rate() {
        let mut profiler = JitProfiler::with_threshold(100);
        let key = mk(42);

        for _ in 0..8 {
            profiler.record_enter(key, None);
            profiler.record_return(key, false);
        }
        for _ in 0..2 {
            profiler.record_enter(key, None);
            profiler.record_return(key, true);
        }

        let profile = profiler.get_profile(key).unwrap();
        assert_eq!(profile.call_count, 10);
        assert_eq!(profile.throw_count, 2);
        assert!((profile.throw_rate() - 0.2).abs() < 0.01);
    }

    #[test]
    fn test_drain_respects_max_count() {
        let mut profiler = JitProfiler::with_threshold(1);
        for i in 0..10u32 {
            profiler.record_enter(mk(i), Some(64));
        }
        assert_eq!(profiler.pending_compile_count(), 10);

        let batch = profiler.drain_hot_queue(3);
        assert_eq!(batch.len(), 3);
        assert_eq!(profiler.pending_compile_count(), 7);
    }

    #[test]
    fn test_already_hot_does_not_re_enqueue() {
        let mut profiler = JitProfiler::with_threshold(2);
        let key = mk(55);

        // Đủ threshold ở lần gọi thứ 2
        profiler.record_enter(key, None);
        let hot = profiler.record_enter(key, None);
        assert!(hot);
        assert_eq!(profiler.pending_compile_count(), 1);

        // Các lần gọi tiếp theo không enqueue lại
        for _ in 0..10 {
            let hot2 = profiler.record_enter(key, None);
            assert!(!hot2, "should not re-enqueue after already hot");
        }
        assert_eq!(profiler.pending_compile_count(), 1);
    }
}
