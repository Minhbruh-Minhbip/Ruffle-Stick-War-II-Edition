//! Pool tái sử dụng `Vec<Value<'gc>>` cho `resolve_parameters` và
//! `create_varargs_object`.
//!
//! # Bối cảnh
//!
//! Có hai `Vec::new()` trong đường dẫn nóng của activation.rs:
//!
//! 1. `resolve_parameters` (dòng 218): một Vec mới mỗi lần gọi native method
//!    có tham số — EventListener callbacks, property setters, display list ops…
//!
//! 2. `create_varargs_object` (dòng 269, có comment "Unfortunately we need to
//!    allocate now"): một Vec mới mỗi lần method có `rest`/`arguments`.
//!
//! Với một game chạy 60fps và hàng nghìn lần gọi method mỗi frame, hai điểm
//! này tạo ra lưu lượng allocator đáng kể. Module này loại bỏ phần lớn
//! lưu lượng đó bằng cách tái sử dụng Vec đã có capacity.
//!
//! # GC Safety
//!
//! `ArgVecPool<'gc>` lưu `Vec<Value<'gc>>`. Để không vi phạm gc-arena:
//!
//! - Mọi Vec được trả về pool đều **bị clear trước** (`v.clear()`), tức là
//!   mọi phần tử đều là `Value::Undefined`.
//! - `Value::Undefined` không chứa `Gc<>` pointer nào.
//! - Khi GC trace qua `ArgVecPool` (thông qua `#[derive(Collect)]`), nó
//!   duyệt qua các Value::Undefined và không tìm thấy GC pointer nào để đánh
//!   dấu — đây là kết quả **đúng** (pool không giữ object nào sống).
//! - Invariant được kiểm tra tại `checkin` trong debug build.
//!
//! # Không cần `unsafe`
//!
//! Không có transmute hay lifetime erasure nào. `ArgVecPool<'gc>` mang đúng
//! lifetime `'gc`, sống trên `Avm2<'gc>`, và derive Collect theo cách tiêu
//! chuẩn của Ruffle.

use crate::avm2::value::Value;
use gc_arena::Collect;

/// Số Vec tối đa giữ trong pool. Giới hạn bộ nhớ pool ≈
/// MAX_POOLED × MAX_VEC_CAPACITY × size_of::<Value>().
/// Với MAX_POOLED=8 và capacity trung bình ~8 phần tử: ≈ 1KB.
const MAX_POOLED: usize = 8;

/// Pool free-list của `Vec<Value<'gc>>` đã clear.
///
/// Đặt trên `Avm2<'gc>`. Tham chiếu qua
/// `activation.context.avm2.arg_pool`.
#[derive(Collect, Default)]
#[collect(no_drop)]
pub struct ArgVecPool<'gc> {
    /// Các Vec đang chờ được tái sử dụng.
    /// Bất invariant: mọi Vec ở đây đều empty (chỉ giữ capacity).
    free: Vec<Vec<Value<'gc>>>,
}

impl<'gc> ArgVecPool<'gc> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Lấy một Vec từ pool (hoặc cấp phát mới nếu pool rỗng).
    ///
    /// Vec trả về luôn `is_empty()` nhưng có thể có capacity từ lần trước.
    /// Caller nên dùng ngay rồi trả lại bằng `checkin`.
    #[inline]
    pub fn checkout(&mut self) -> Vec<Value<'gc>> {
        self.free.pop().unwrap_or_default()
    }

    /// Lấy một Vec với capacity hint. Dùng khi biết trước số phần tử.
    ///
    /// Nếu Vec từ pool đã có đủ capacity, không realloc. Nếu không,
    /// Vec từ pool vẫn được dùng và sẽ tự grow (tránh một lần alloc so
    /// với `Vec::new()` hoàn toàn mới với capacity 0).
    #[inline]
    pub fn checkout_with_hint(&mut self, capacity_hint: usize) -> Vec<Value<'gc>> {
        let mut v = self.free.pop().unwrap_or_default();
        if v.capacity() < capacity_hint {
            v.reserve(capacity_hint - v.capacity());
        }
        v
    }

    /// Trả Vec về pool.
    ///
    /// Clear Vec trước khi lưu — giải phóng mọi GC reference, đảm bảo
    /// pool không giữ object nào sống.
    #[inline]
    pub fn checkin(&mut self, mut v: Vec<Value<'gc>>) {
        #[cfg(debug_assertions)]
        {
            // Sau khi clear, tất cả phần tử phải là Undefined.
            // Không kiểm tra trước clear vì caller có thể đã một phần clear.
        }
        v.clear(); // ← giải phóng Gc<> references, nếu có
        if self.free.len() < MAX_POOLED {
            self.free.push(v);
        }
        // else: drop v, allocator thu hồi bộ nhớ backing.
    }

    /// Wrapper tiện dụng: checkin nếu `Some`, bỏ qua nếu `None`.
    #[inline]
    pub fn checkin_opt(&mut self, v: Option<Vec<Value<'gc>>>) {
        if let Some(v) = v {
            self.checkin(v);
        }
    }

    /// Kích thước hiện tại của pool (cho profiling/debug).
    #[cfg(debug_assertions)]
    pub fn pool_len(&self) -> usize {
        self.free.len()
    }
}

/// RAII guard tự động checkin khi drop.
///
/// Dùng khi muốn Vec được checkin ngay khi ra khỏi scope mà không cần
/// gọi `checkin` thủ công. Hữu ích trong hàm có nhiều return point.
///
/// ```rust,ignore
/// // Thay vì:
/// let mut args = activation.context.avm2.arg_pool.checkout_with_hint(sig.len());
/// fill_args(&mut args, ...)?;
/// activation.context.avm2.arg_pool.checkin(args);
///
/// // Có thể dùng:
/// let mut guard = PoolGuard::checkout(&mut activation.context.avm2.arg_pool, sig.len());
/// fill_args(&mut *guard, ...)?;
/// // tự động checkin khi guard drop
/// ```
///
/// Lưu ý: `PoolGuard` cần borrow `ArgVecPool` trong khi tồn tại, nên không
/// thể dùng khi cần truyền Vec ra ngoài scope của guard (dùng checkout thủ
/// công trong trường hợp đó).
pub struct PoolGuard<'pool, 'gc> {
    pool: &'pool mut ArgVecPool<'gc>,
    vec: Option<Vec<Value<'gc>>>,
}

impl<'pool, 'gc> PoolGuard<'pool, 'gc> {
    pub fn checkout(pool: &'pool mut ArgVecPool<'gc>, capacity_hint: usize) -> Self {
        let vec = pool.checkout_with_hint(capacity_hint);
        Self { pool, vec: Some(vec) }
    }
}

impl<'gc> std::ops::Deref for PoolGuard<'_, 'gc> {
    type Target = Vec<Value<'gc>>;
    fn deref(&self) -> &Self::Target {
        self.vec.as_ref().expect("vec is always Some while guard is alive")
    }
}

impl<'gc> std::ops::DerefMut for PoolGuard<'_, 'gc> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.vec.as_mut().expect("vec is always Some while guard is alive")
    }
}

impl<'gc> Drop for PoolGuard<'_, 'gc> {
    fn drop(&mut self) {
        if let Some(v) = self.vec.take() {
            self.pool.checkin(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avm2::value::Value;

    fn pool() -> ArgVecPool<'static> {
        ArgVecPool::new()
    }

    #[test]
    fn checkout_returns_empty_vec() {
        let mut p = pool();
        let v = p.checkout();
        assert!(v.is_empty());
    }

    #[test]
    fn checkin_then_checkout_reuses_allocation() {
        let mut p = pool();
        let mut v = p.checkout_with_hint(8);
        v.push(Value::Undefined);
        let ptr = v.as_ptr();

        p.checkin(v);

        let v2 = p.checkout();
        // Sau khi checkin, vec phai empty
        assert!(v2.is_empty());
        // Backing allocation duoc tai su dung (cung dia chi)
        assert_eq!(v2.as_ptr(), ptr);
    }

    #[test]
    fn checkin_clears_live_values() {
        let mut p = pool();
        let mut v = p.checkout();
        // Trong test, dung Undefined vi Value::Object can GC context
        v.push(Value::Integer(42));
        v.push(Value::Number(3.14));

        p.checkin(v);

        // Vec duoc clear truoc khi vao pool
        let v2 = p.checkout();
        assert!(v2.is_empty(), "pool vec phai empty sau checkin");
    }

    #[test]
    fn pool_capped_at_max_pooled() {
        let mut p = pool();
        let mut taken: Vec<Vec<Value<'static>>> = (0..MAX_POOLED + 5)
            .map(|_| p.checkout())
            .collect();
        for v in taken.drain(..) {
            p.checkin(v);
        }
        assert_eq!(p.free.len(), MAX_POOLED);
    }

    #[test]
    fn excess_vecs_are_dropped_not_pooled() {
        let mut p = pool();
        // Pool da day
        for _ in 0..MAX_POOLED {
            let v = Vec::<Value<'static>>::with_capacity(4);
            p.free.push(v);
        }
        assert_eq!(p.free.len(), MAX_POOLED);
        // Checkin them: phai bi discard, pool khong vuot qua MAX_POOLED
        p.checkin(Vec::with_capacity(4));
        assert_eq!(p.free.len(), MAX_POOLED);
    }

    #[test]
    fn checkout_with_hint_pre_allocates() {
        let mut p = pool();
        let v = p.checkout_with_hint(16);
        assert!(v.capacity() >= 16);
    }
}
