/// # Hotspot Filter — Bộ lọc phân loại method JIT-eligible
///
/// Sau khi một method vượt ngưỡng `call_count`, không phải tất cả đều nên
/// được JIT compile. Module này cung cấp bộ lọc đánh giá "JIT worthiness".

use crate::avm2::jit::profiler::{MethodProfile, OpcodeHistogram};

// ─────────────────────────────────────────────────────────────────────────────
// JIT Eligibility — tiêu chí quyết định có JIT không
// ─────────────────────────────────────────────────────────────────────────────

/// Kết quả đánh giá JIT eligibility.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JitEligibility {
    /// Method đủ điều kiện JIT. `score` dùng để ưu tiên compile.
    Eligible { score: u64 },

    /// Method bị loại vì lý do cụ thể.
    Ineligible { reason: IneligibleReason },
}

/// Lý do method không đủ điều kiện JIT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IneligibleReason {
    /// Bytecode quá nhỏ — overhead JIT không đáng.
    TooSmall { op_count: u32 },

    /// Bytecode quá lớn — nguy cơ compile time quá dài.
    TooLarge { op_count: u32 },

    /// Method throw exception quá nhiều — cần deopt path phức tạp.
    TooManyExceptions { throw_rate: f32 },

    /// Chứa opcode chưa được backend hỗ trợ.
    UnsupportedOpcode { op_byte: u8 },

    /// Method được gọi từ nhiều call site khác nhau với callee không ổn định
    /// (polymorphic) — lợi ích inlining thấp, rủi ro cao.
    HighlyPolymorphic,
}

/// Cấu hình cho bộ lọc.
#[derive(Debug, Clone)]
pub struct FilterConfig {
    /// Kích thước bytecode tối thiểu (số opcode) để JIT có lợi.
    pub min_op_count: u32,

    /// Kích thước bytecode tối đa (số opcode) để tránh compile quá lâu.
    pub max_op_count: u32,

    /// Ngưỡng throw_rate — method ném exception thường xuyên hơn tỉ lệ này
    /// sẽ bị loại.
    pub max_throw_rate: f32,

    /// Danh sách opcode (bytes) mà backend chưa hỗ trợ.
    /// Method chứa bất kỳ opcode nào trong list này sẽ bị loại.
    ///
    /// Bước 1: Blacklist toàn bộ opcode phức tạp để bắt đầu.
    /// Bước 2+: Thu hẹp dần khi backend hỗ trợ thêm.
    pub unsupported_opcodes: Vec<u8>,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            min_op_count: 10,
            max_op_count: 5_000,
            max_throw_rate: 0.3, // >30% throw → bỏ qua
            unsupported_opcodes: INITIAL_UNSUPPORTED_OPCODES.to_vec(),
        }
    }
}

/// Danh sách opcode AVM2 chưa hỗ trợ JIT ở Bước 1.
///
/// Các opcode này yêu cầu runtime type information hoặc complex semantics
/// mà backend JIT chưa xử lý được. Danh sách sẽ thu hẹp dần theo các bước.
///
/// Reference: AVM2 Overview spec, Adobe, §3 — Instruction Set
pub const INITIAL_UNSUPPORTED_OPCODES: &[u8] = &[
    // ── Closure / scope manipulation ──────────────────────────────────────
    0x40, // newfunction   — tạo closure, cần GC interaction
    0x58, // newclass      — tạo class, cần verifier
    0x59, // getdescendants — E4X, rất phức tạp
    0x5A, // newcatch      — exception handler setup

    // ── Dynamic dispatch ──────────────────────────────────────────────────
    0x41, // call          — dynamic call, không biết target tĩnh
    0x45, // callsuper     — super dispatch
    0x4E, // callsupervoid — super dispatch (void)
    0x4C, // callproplex   — property lookup + call

    // ── with / global scope ───────────────────────────────────────────────
    0x30, // pushwith      — thay đổi scope chain
    0x1C, // hasnext2      — for-in loop, cần runtime support

    // ── Exception / unwind ───────────────────────────────────────────────
    0x03, // throw         — cần unwind stack, deopt
    // (try/catch được xử lý qua exception table, không phải opcode)

    // ── Weak typing ───────────────────────────────────────────────────────
    0x29, // pop           — safe nhưng để sau
    0xEF, // debug         — debugger integration
    0xF0, // debugline
    0xF1, // debugfile
];

// ─────────────────────────────────────────────────────────────────────────────
// HotspotFilter
// ─────────────────────────────────────────────────────────────────────────────

/// Bộ lọc đánh giá một method có đáng JIT compile không.
#[derive(Debug)]
pub struct HotspotFilter {
    pub config: FilterConfig,
}

impl HotspotFilter {
    pub fn new(config: FilterConfig) -> Self {
        Self { config }
    }

    /// Đánh giá một `MethodProfile` và trả về `JitEligibility`.
    pub fn evaluate(&self, profile: &MethodProfile) -> JitEligibility {
        let hist = &profile.opcode_histogram;
        let total_ops = hist.total_ops();

        // ── Check 1: Kích thước bytecode ─────────────────────────────────
        if total_ops < self.config.min_op_count {
            return JitEligibility::Ineligible {
                reason: IneligibleReason::TooSmall { op_count: total_ops },
            };
        }
        if total_ops > self.config.max_op_count {
            return JitEligibility::Ineligible {
                reason: IneligibleReason::TooLarge { op_count: total_ops },
            };
        }

        // ── Check 2: Exception rate ───────────────────────────────────────
        if profile.throw_rate() > self.config.max_throw_rate {
            return JitEligibility::Ineligible {
                reason: IneligibleReason::TooManyExceptions {
                    throw_rate: profile.throw_rate(),
                },
            };
        }

        // ── Check 3: Unsupported opcodes ──────────────────────────────────
        for &op_byte in &self.config.unsupported_opcodes {
            if hist.count_for(op_byte) > 0 {
                return JitEligibility::Ineligible {
                    reason: IneligibleReason::UnsupportedOpcode { op_byte },
                };
            }
        }

        // ── Check 4: Polymorphism (optional, heuristic) ───────────────────
        let poly_ratio = self.polymorphism_ratio(profile);
        if poly_ratio > 0.7 {
            return JitEligibility::Ineligible {
                reason: IneligibleReason::HighlyPolymorphic,
            };
        }

        // ── Eligible: tính score ──────────────────────────────────────────
        let score = self.compute_score(profile);
        JitEligibility::Eligible { score }
    }

    /// Tính điểm ưu tiên compile — cao hơn = compile trước.
    ///
    /// Công thức: `heat_score * bytecode_complexity_factor`
    /// - `heat_score` = exec_op_count × call_count
    /// - `bytecode_complexity_factor` ∈ [1.0, 2.0] — phức tạp hơn = JIT mang lại lợi ích hơn
    fn compute_score(&self, profile: &MethodProfile) -> u64 {
        let base = profile.heat_score();

        // Bonus cho method có nhiều arithmetic ops (JIT giỏi ở đây).
        let arith_bonus = self.arithmetic_density(&profile.opcode_histogram);
        let factor = 1.0 + arith_bonus; // 1.0 → 2.0

        (base as f64 * factor) as u64
    }

    /// Mật độ arithmetic ops (0.0 → 1.0).
    /// Arithmetic ops: add, subtract, multiply, divide, modulo, negate, ...
    fn arithmetic_density(&self, hist: &OpcodeHistogram) -> f64 {
        const ARITH_OPS: &[u8] = &[
            0xA0, // add
            0xA1, // subtract
            0xA2, // multiply
            0xA3, // divide
            0xA4, // modulo
            0xC0, // increment_i
            0xC1, // decrement_i
            0x91, // increment
            0x93, // decrement
            0x90, // negate
            0x8F, // negate_i
            0xA5, // lshift
            0xA6, // rshift
            0xA7, // urshift
            0xA8, // bitand
            0xA9, // bitor
            0xAA, // bitxor
            0x97, // bitnot
        ];

        let total = hist.total_ops() as f64;
        if total == 0.0 {
            return 0.0;
        }

        let arith_count: u32 = ARITH_OPS.iter()
            .map(|&b| hist.count_for(b) as u32)
            .sum();

        (arith_count as f64 / total).min(1.0)
    }

    /// Tỉ lệ polymorphic call sites trong method (0.0 → 1.0).
    /// 0.0 = mọi call site đều monomorphic (tốt cho JIT)
    /// 1.0 = mọi call site đều polymorphic (xấu cho JIT)
    fn polymorphism_ratio(&self, profile: &MethodProfile) -> f64 {
        if profile.call_sites.is_empty() {
            return 0.0;
        }

        let poly_count = profile.call_sites.iter()
            .filter(|cs| cs.monomorphic_rate() < 0.9)
            .count();

        poly_count as f64 / profile.call_sites.len() as f64
    }
}

impl Default for HotspotFilter {
    fn default() -> Self {
        Self::new(FilterConfig::default())
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avm2::jit::profiler::{MethodKey, MethodProfile};

    fn make_profile_with_ops(ops: &[u8]) -> MethodProfile {
        let key = MethodKey::new(0, 1);
        let mut profile = MethodProfile::new(key); // MethodProfile::new est privée, accès via test feature
        for &op in ops {
            profile.opcode_histogram.record(op);
        }
        profile
    }

    #[test]
    fn test_too_small_rejected() {
        let filter = HotspotFilter::default();
        // Chỉ 5 ops < min 10
        let profile = make_profile_with_ops(&[0x10, 0x10, 0x73, 0x60, 0x47]);
        assert!(matches!(
            filter.evaluate(&profile),
            JitEligibility::Ineligible { reason: IneligibleReason::TooSmall { .. } }
        ));
    }

    #[test]
    fn test_unsupported_opcode_rejected() {
        let filter = HotspotFilter::default();
        // 20 ops nhưng có newfunction (0x40)
        let mut ops = vec![0x10u8; 19];
        ops.push(0x40); // newfunction — unsupported
        let profile = make_profile_with_ops(&ops);
        assert!(matches!(
            filter.evaluate(&profile),
            JitEligibility::Ineligible {
                reason: IneligibleReason::UnsupportedOpcode { op_byte: 0x40 }
            }
        ));
    }

    #[test]
    fn test_eligible_method_passes_all_checks() {
        let filter = HotspotFilter::default();
        // 20 ops, toàn arithmetic — safe
        let ops: Vec<u8> = vec![0xA0; 20]; // all `add`
        let profile = make_profile_with_ops(&ops);
        assert!(matches!(
            filter.evaluate(&profile),
            JitEligibility::Eligible { .. }
        ));
    }
}
