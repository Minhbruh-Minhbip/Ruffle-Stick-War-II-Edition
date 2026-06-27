//! Polymorphic Inline Cache (PIC) cho `Op::GetPropertyStatic` và
//! `Op::SetPropertyStatic` trong AVM2 interpreter.
//!
//! # Tại sao GC-safe mà không cần `Collect`
//!
//! Mọi giá trị trong bảng này đều là `usize` (raw pointer ép số) hoặc `u32`
//! (slot/disp index). Không có `Gc<>` nào được lưu.
//!
//! - **VTable key**: `Gc::as_ptr(vtable.0).cast::<()>() as usize`.
//!   VTable sống cùng ClassObject, ClassObject sống trong Domain scope chain,
//!   Domain không bao giờ unload trong khi có Activation đang chạy (gc-arena
//!   mutation guard). Non-moving GC đảm bảo địa chỉ không bao giờ thay đổi.
//!
//! - **Op site key**: `op as *const Op as usize` — con trỏ vào phần tử cụ thể
//!   của `verified_info.parsed_code` (cached, không tái cấp phát).
//!
//! - **`Resolved`**: chỉ chứa `u32` index, không có GC pointer.
//!
//! => `IcSiteTable` không implement `Collect`, không cần `Lock<>`, dùng
//! `std::cell::Cell` và `std::cell::RefCell` là đúng đắn.

use crate::avm2::property::Property;
use crate::avm2::vtable::VTable;
use gc_arena::Gc;
use std::cell::Cell;
use std::cell::RefCell;
use std::collections::HashMap;
use gc_arena::Collect;

/// Kết quả resolve đã cache — chỉ data, không GC pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolved {
    /// Đọc/ghi trực tiếp `slot_table[slot_id]` trên `ScriptObjectData`.
    /// Dùng cho `Property::Slot` và `Property::ConstSlot` (chỉ GET).
    Slot(u32),
}
// Lưu ý: Method và Virtual được bỏ khỏi Resolved có chủ ý:
// - Method (GetProperty): tạo bound FunctionObject có identity semantics
//   phức tạp (removeEventListener cần stable identity) — không cache.
// - Virtual getter: gọi AS3 code, có side effect — không cache.
// - Virtual setter: tương tự.
// Phase 2 có thể thêm Resolved::Method(u32) cho CallProperty khi đã
// phân tích kỹ hơn.

const MAX_POLY: usize = 4;

/// Trạng thái nội của một slot — `Copy` để dùng với `std::cell::Cell`.
#[derive(Clone, Copy, Default)]
enum SlotState {
    #[default]
    Empty,
    Filled {
        keys: [usize; MAX_POLY],
        slot_ids: [u32; MAX_POLY],
        len: u8,
    },
    Megamorphic,
}

/// Cache gắn với một callsite bytecode cụ thể.
///
/// `std::cell::Cell<SlotState>` là đúng vì:
/// - `SlotState` là `Copy` (swap toàn bộ state mỗi lần, không borrow nội bộ)
/// - AVM2 đơn luồng → không cần `Mutex`
/// - Không lưu `Gc<>` → không cần write barrier
#[derive(Default)]
pub struct CacheSlot {
    state: Cell<SlotState>,
    #[cfg(debug_assertions)]
    pub hits: Cell<u64>,
    #[cfg(debug_assertions)]
    pub misses: Cell<u64>,
    #[cfg(debug_assertions)]
    pub mega_transitions: Cell<u32>,
}

impl CacheSlot {
    /// Tra nhanh. `None` = miss hoặc megamorphic.
    /// Không deref `vtable_key`, chỉ so sánh số nguyên.
    #[inline(always)]
    pub fn lookup(&self, vtable_key: usize) -> Option<Resolved> {
        match self.state.get() {
            SlotState::Empty | SlotState::Megamorphic => {
                #[cfg(debug_assertions)]
                self.misses.set(self.misses.get() + 1);
                None
            }
            SlotState::Filled { keys, slot_ids, len } => {
                // Linear scan tối đa 4 phần tử — branch predictor rất tốt ở đây.
                for i in 0..(len as usize) {
                    if keys[i] == vtable_key {
                        #[cfg(debug_assertions)]
                        self.hits.set(self.hits.get() + 1);
                        return Some(Resolved::Slot(slot_ids[i]));
                    }
                }
                #[cfg(debug_assertions)]
                self.misses.set(self.misses.get() + 1);
                None
            }
        }
    }

    /// Ghi vào cache. Chỉ gọi sau khi `lookup` trả `None`.
    pub fn update(&self, vtable_key: usize, resolved: Resolved) {
        let Resolved::Slot(slot_id) = resolved;
        let new_state = match self.state.get() {
            SlotState::Megamorphic => return,
            SlotState::Empty => {
                let mut keys = [0usize; MAX_POLY];
                let mut slot_ids = [0u32; MAX_POLY];
                keys[0] = vtable_key;
                slot_ids[0] = slot_id;
                SlotState::Filled { keys, slot_ids, len: 1 }
            }
            SlotState::Filled { mut keys, mut slot_ids, len } => {
                let n = len as usize;
                // Phòng thủ: không thêm key đã có.
                for i in 0..n {
                    if keys[i] == vtable_key {
                        return;
                    }
                }
                if n < MAX_POLY {
                    keys[n] = vtable_key;
                    slot_ids[n] = slot_id;
                    SlotState::Filled { keys, slot_ids, len: len + 1 }
                } else {
                    #[cfg(debug_assertions)]
                    self.mega_transitions.set(self.mega_transitions.get() + 1);
                    SlotState::Megamorphic
                }
            }
        };
        self.state.set(new_state);
    }
}

/// Bảng IC cho toàn bộ callsite trong một session.
///
/// Đặt trên `Avm2<'gc>`, sống xuyên nhiều lần gọi hàm AVM2.
#[derive(Collect, Default)]
#[collect(no_drop)]
pub struct IcSiteTable {
    /// op_ptr (usize) → CacheSlot.
    /// `Box<CacheSlot>` đảm bảo địa chỉ slot cố định khi HashMap resize.
    slots: RefCell<HashMap<usize, Box<CacheSlot>>>,
}

impl IcSiteTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Điểm vào duy nhất từ interpreter.
    ///
    /// Trả `Some(Resolved::Slot(id))` nếu cache hit hoặc slow_path thành công
    /// và property là Slot/ConstSlot (cacheable).
    /// Trả `None` nếu property là Method/Virtual (caller phải dùng đường cũ).
    ///
    /// **Đảm bảo quan trọng**: `slow_path` KHÔNG được giữ borrow vào `slots`.
    /// Hàm này cẩn thận release borrow trước khi gọi `slow_path` vì closure
    /// đó có thể re-enter interpreter (getter AS3 có side effect) dẫn đến
    /// borrow panic. Thực ra với thiết kế hiện tại (không cache Virtual/Method)
    /// slow_path chỉ gọi `vtable.get_trait()` — pure lookup, không re-enter —
    /// nhưng drop-trước-gọi vẫn là đúng theo nguyên tắc.
    #[inline]
    pub fn resolve(
        &self,
        op_ptr: usize,
        vtable_key: usize,
        slow_path: impl FnOnce() -> Option<Resolved>,
    ) -> Option<Resolved> {
        // Fast-path: borrow ngắn, chỉ để lookup.
        {
            let slots = self.slots.borrow();
            if let Some(slot) = slots.get(&op_ptr) {
                if let Some(r) = slot.lookup(vtable_key) {
                    return Some(r);
                }
            }
        } // <-- borrow drop ở đây, TRƯỚC khi gọi slow_path.

        let resolved = slow_path()?;

        // Update cache.
        let mut slots = self.slots.borrow_mut();
        let slot = slots.entry(op_ptr).or_insert_with(|| Box::new(CacheSlot::default()));
        slot.update(vtable_key, resolved);
        Some(resolved)
    }

    #[cfg(debug_assertions)]
    pub fn debug_stats(&self, op_ptr: usize) -> Option<(u64, u64, u32)> {
        self.slots.borrow().get(&op_ptr).map(|s| {
            (s.hits.get(), s.misses.get(), s.mega_transitions.get())
        })
    }
}

/// Lấy IC key từ VTable. Dùng `VTable::as_ptr()` vừa thêm vào vtable.rs.
///
/// Kết quả là raw pointer-as-usize, không deref, chỉ dùng để so sánh.
#[inline(always)]
pub fn vtable_ic_key<'gc>(vtable: VTable<'gc>) -> usize {
    vtable.as_ptr() as usize
}

/// Chuyển `Property` (từ `vtable.get_trait()`) sang `Resolved` cacheble.
/// Trả `None` cho các variant không cache được (Method, Virtual).
#[inline(always)]
pub fn property_to_resolved(prop: Property, for_write: bool) -> Option<Resolved> {
    match prop {
        Property::Slot { slot_id } => Some(Resolved::Slot(slot_id as u32)),
        // ConstSlot: cache được cho GET (đọc bình thường),
        // KHÔNG cache cho SET (ghi vào const slot sẽ bị VerifyError — không nên
        // xảy ra với code hợp lệ nhưng an toàn hơn là để slow path xử lý).
        Property::ConstSlot { slot_id } if !for_write => Some(Resolved::Slot(slot_id as u32)),
        Property::ConstSlot { .. } => None,
        // Method: tạo bound FunctionObject có identity semantics (EventDispatcher
        // dùng object identity để so sánh listener) — không cache để tránh tạo
        // nhiều FunctionObject khác nhau cho cùng một property.
        Property::Method { .. } => None,
        // Virtual getter/setter: gọi AS3 code, có side effect — không cache.
        Property::Virtual { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_vtable_key(id: usize) -> usize {
        id.wrapping_mul(0x1001) | 0x8000_0000
    }

    fn fake_op_ptr(id: usize) -> usize {
        id.wrapping_mul(0x100) | 0x4000_0000
    }

    #[test]
    fn monomorphic_one_miss_then_all_hits() {
        let slot = CacheSlot::default();
        let vt = fake_vtable_key(1);

        assert_eq!(slot.lookup(vt), None);
        slot.update(vt, Resolved::Slot(5));

        for _ in 0..9_999 {
            assert_eq!(slot.lookup(vt), Some(Resolved::Slot(5)));
        }
        #[cfg(debug_assertions)]
        {
            assert_eq!(slot.misses.get(), 1);
            assert_eq!(slot.hits.get(), 9_999);
        }
    }

    #[test]
    fn polymorphic_four_classes_all_cached() {
        let slot = CacheSlot::default();
        let vts = [1, 2, 3, 4].map(fake_vtable_key);
        let slots_ids = [0u32, 3, 7, 12];

        for (&vt, &sid) in vts.iter().zip(slots_ids.iter()) {
            assert_eq!(slot.lookup(vt), None);
            slot.update(vt, Resolved::Slot(sid));
        }
        for (&vt, &sid) in vts.iter().zip(slots_ids.iter()) {
            assert_eq!(slot.lookup(vt), Some(Resolved::Slot(sid)));
        }

        #[cfg(debug_assertions)]
        assert_eq!(slot.mega_transitions.get(), 0);
    }

    #[test]
    fn fifth_class_triggers_megamorphic_exactly_once() {
        let slot = CacheSlot::default();
        for i in 0..50 {
            slot.update(fake_vtable_key(i), Resolved::Slot(i as u32));
        }
        // Goi them khong tao them transition
        for i in 50..100 {
            slot.update(fake_vtable_key(i), Resolved::Slot(i as u32));
        }
        // Moi lookup la None sau mega
        assert_eq!(slot.lookup(fake_vtable_key(0)), None);

        #[cfg(debug_assertions)]
        assert_eq!(slot.mega_transitions.get(), 1);
    }

    #[test]
    fn two_callsites_same_vtable_independent() {
        let table = IcSiteTable::new();
        let site_a = fake_op_ptr(10);
        let site_b = fake_op_ptr(20);
        let vt = fake_vtable_key(1);

        table.resolve(site_a, vt, || Some(Resolved::Slot(0)));
        table.resolve(site_b, vt, || Some(Resolved::Slot(9)));

        let a = table.resolve(site_a, vt, || panic!("khong goi slow path"));
        let b = table.resolve(site_b, vt, || panic!("khong goi slow path"));
        assert_eq!(a, Some(Resolved::Slot(0)));
        assert_eq!(b, Some(Resolved::Slot(9)));
    }

    #[test]
    fn none_from_slow_path_is_not_cached() {
        let table = IcSiteTable::new();
        let site = fake_op_ptr(5);
        let vt = fake_vtable_key(1);

        assert_eq!(table.resolve(site, vt, || None), None);

        let mut called = false;
        table.resolve(site, vt, || {
            called = true;
            None
        });
        assert!(called, "slow path phai duoc goi lai vi None khong cache");
    }

    #[test]
    fn property_to_resolved_mapping() {
        assert_eq!(
            property_to_resolved(Property::Slot { slot_id: 3 }, false),
            Some(Resolved::Slot(3))
        );
        assert_eq!(
            property_to_resolved(Property::ConstSlot { slot_id: 5 }, false),
            Some(Resolved::Slot(5))
        );
        assert_eq!(
            property_to_resolved(Property::ConstSlot { slot_id: 5 }, true),
            None
        );
        assert_eq!(
            property_to_resolved(Property::Method { disp_id: 2 }, false),
            None
        );
        assert_eq!(
            property_to_resolved(
                Property::Virtual { get: Some(1), set: Some(2) },
                false
            ),
            None
        );
    }
}
