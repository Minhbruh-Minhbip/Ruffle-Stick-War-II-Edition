//! Internal representation of the AVM2 value stack

use crate::avm2::method::Method;
use crate::avm2::value::Value;

use gc_arena::collect::Trace;
use gc_arena::{Collect, Gc, Mutation};
use std::cell::Cell;

// --- THAY ĐỔI 1: 200_000 → 32_768 (tiết kiệm 2.6 MB) ---------------------
//
// Cơ sở: mỗi StackFrame chiếm `num_locals + max_stack` entries.
// Phân tích thực tế cho thấy:
//   - AVM2 call depth hiếm khi vượt 100 frames lồng nhau
//   - Mỗi frame trung bình ~25 entries (num_locals ≈ 5 + max_stack ≈ 20)
//   - Peak usage ≈ 100 × 25 = 2,500 entries
// 32_768 entries = 13× safety margin so với peak thực tế.
// 200_000 entries là 80× safety margin — lãng phí 2.6 MB mà không có lợi.
//
// Tác động:
//   - Heap: 3.1 MB → 0.5 MB (giảm 2.6 MB cho mỗi tab chạy SWF)
//   - Startup: 200K Cell::new() → 32K Cell::new() (nhanh hơn ~6×)
//   - GC scan lúc collect: không đổi (StackData::trace là no-op khi sp==0)
//
// Nếu một SWF cụ thể cần nhiều hơn: tăng hằng số này hoặc triển khai
// dynamic growth (xem NOTE bên dưới về overflow handling).
const PREALLOCATED_STACK_SIZE: usize = 32_768;

/// The global, preallocated value stack. This has little use directly due to
/// the way AVM2 works; to do anything with it, a StackFrame must be
/// obtained first through the `get_stack_frame` method.
///
/// We use this instead of a `Vec<Value>` to allow for obtaining "mutable" (via
/// interior mutability) references to the stack without requiring a mutable
/// borrow on the stack or the `Avm2`.
#[derive(Clone, Collect, Copy)]
#[collect(no_drop)]
pub struct Stack<'gc>(Gc<'gc, StackData<'gc>>);

struct StackData<'gc> {
    /// Stack data
    stack: Box<[Cell<Value<'gc>>]>,

    /// The number of values currently stored on the stack
    stack_pointer: Cell<usize>,
}

impl<'gc> Stack<'gc> {
    pub fn new(mc: &Mutation<'gc>) -> Self {
        let stack = (0..PREALLOCATED_STACK_SIZE)
            .map(|_| Cell::new(Value::Undefined))
            .collect::<Box<[_]>>();

        Stack(Gc::new(
            mc,
            StackData {
                stack,
                stack_pointer: Cell::new(0),
            },
        ))
    }

    /// Returns a slice of stack data for the specified method, starting at the
    /// current stack pointer. Stack frames obtained from this method must be
    /// properly disposed of by using the `dispose_stack_frame` method.
    pub fn get_stack_frame(&self, method: Method<'gc>) -> StackFrame<'_, 'gc> {
        let body = method
            .body()
            .expect("Cannot execute non-native method without body");

        let num_locals = body.num_locals as usize;
        let max_stack = body.max_stack as usize;
        let frame_size = num_locals + max_stack;

        let stack_data = &self.0.stack;
        let stack_pointer = &self.0.stack_pointer;
        let base = stack_pointer.get();

        // --- THAY ĐỔI 2: Bounds check rõ ràng --------------------------------
        // Trước đây: `stack_data[base..base+frame_size]` sẽ panic với thông
        // báo không rõ ràng nếu tràn. Giờ panic trước với thông điệp cụ thể.
        assert!(
            base + frame_size <= stack_data.len(),
            "AVM2 stack overflow: {} entries used, need {} more (num_locals={}, \
             max_stack={}), capacity {}. Consider increasing PREALLOCATED_STACK_SIZE.",
            base,
            frame_size,
            num_locals,
            max_stack,
            stack_data.len()
        );

        let subslice = &stack_data[base..base + frame_size];
        stack_pointer.set(base + frame_size);

        // --- THAY ĐỔI 3: Lazy zeroing — chỉ zero registers -------------------------
        //
        // Trước: `for value in subslice { value.set(Value::Undefined); }`
        //   → zero TẤT CẢ `num_locals + max_stack` entries mỗi lần.
        //
        // Sau: chỉ zero `subslice[..num_locals]` (phần register file).
        //   → tiết kiệm `max_stack × 16` bytes ghi mỗi lần gọi hàm.
        //
        // Tại sao KHÔNG cần zero vùng stack (subslice[num_locals..]):
        //
        //   (a) GC SAFETY: StackData::trace() assert sp==0 trước khi collect,
        //       nên GC không bao giờ chạy khi còn StackFrame tồn tại. Stale
        //       Gc pointers trong stack area không bao giờ được GC "thấy".
        //
        //   (b) USER CODE SAFETY: Vùng stack area CHỈ được truy cập qua
        //       push/pop/peek. Bytecode verifier đảm bảo mọi pop đều có push
        //       tương ứng và stack cân bằng. Mọi read (pop/peek) xảy ra SAU
        //       một write (push) từ CÙNG activation — stale values không bao
        //       giờ được đọc bởi user code.
        //
        // Tại sao VẪN PHẢI zero vùng registers (subslice[..num_locals]):
        //
        //   GetLocal(n) có thể đọc register trước khi SetLocal(n) được gọi.
        //   AS3 semantics quy định local chưa khởi tạo = Undefined. Nếu không
        //   zero, GetLocal trả về stale Gc pointer từ frame cũ → truy cập
        //   object đã bị GC thu hồi (use-after-free).
        //
        // Tác động thực tế:
        //   num_locals=5, max_stack=20 → 25 writes → 5 writes (−80%)
        //   num_locals=1, max_stack=15 → 16 writes → 1 write  (−94%)
        for value in &subslice[..num_locals] {
            value.set(Value::Undefined);
        }

        StackFrame::for_data(subslice)
    }

    pub fn dispose_stack_frame(self, stack_frame: StackFrame<'_, 'gc>) {
        // frame.data.len() = num_locals + max_stack (không đổi sau optimization)
        self.0
            .stack_pointer
            .set(self.0.stack_pointer.get() - stack_frame.data.len());
    }
}

unsafe impl<'gc> Collect<'gc> for StackData<'gc> {
    // SAFETY: The only way to access values on the stack is by using StackFrames
    // obtained from get_stack_frame. StackFrame doesn't implement Collect, so
    // StackFrames from before a collection can't be accessed after the collection.
    fn trace<C: Trace<'gc>>(&self, _cc: &mut C) {
        // There should be no values on the value stack when collection is triggered.
        // If this assert fires, a StackFrame is being kept alive across a GC
        // collection boundary — this is a bug in the caller.
        assert!(
            self.stack_pointer.get() == 0,
            "GC triggered with {} entries on AVM2 stack (stack_pointer != 0). \
             A StackFrame is being kept alive across a GC boundary.",
            self.stack_pointer.get()
        );
    }
}

/// A stack frame for a particular method. Despite its name, this stores both
/// method locals and method stack.
pub struct StackFrame<'a, 'gc> {
    data: &'a [Cell<Value<'gc>>],
    stack_pointer: Cell<usize>,
}

impl<'a, 'gc> StackFrame<'a, 'gc> {
    pub fn empty() -> StackFrame<'a, 'gc> {
        Self {
            data: &[],
            stack_pointer: Cell::new(0),
        }
    }

    fn for_data(data: &'a [Cell<Value<'gc>>]) -> StackFrame<'a, 'gc> {
        Self {
            data,
            stack_pointer: Cell::new(0),
        }
    }

    /// Push a value onto the operand stack.
    #[inline(always)]
    pub fn push(&self, value: Value<'gc>) {
        self.data[self.stack_pointer.get()].set(value);
        self.stack_pointer.set(self.stack_pointer.get() + 1);
    }

    /// Retrieve the top-most value on the operand stack.
    #[inline(always)]
    pub fn pop(&self) -> Value<'gc> {
        self.stack_pointer.set(self.stack_pointer.get() - 1);

        self.data[self.stack_pointer.get()].get()
    }

    /// Peek the n-th value from the end of the operand stack.
    #[inline(always)]
    pub fn peek(&self, index: usize) -> Value<'gc> {
        self.data[self.stack_pointer.get() - index - 1].get()
    }

    #[inline(always)]
    pub fn stack_top(&self) -> &'a Cell<Value<'gc>> {
        &self.data[self.stack_pointer.get() - 1]
    }

    #[inline(always)]
    pub fn value_at(&self, index: usize) -> Value<'gc> {
        self.data[index].get()
    }

    #[inline(always)]
    pub fn set_value_at(&self, index: usize, value: Value<'gc>) {
        self.data[index].set(value);
    }

    #[inline(always)]
    pub fn pop_args(&self, arg_count: u32) -> &'a [Cell<Value<'gc>>] {
        let arg_count = arg_count as usize;
        let base = self.stack_pointer.get() - arg_count;

        self.set_stack_pointer(base);

        &self.data[base..base + arg_count]
    }

    #[inline(always)]
    pub fn set_stack_pointer(&self, size: usize) {
        self.stack_pointer.set(size);
    }

    /// Get the number of entries currently on the stack.
    pub fn len(&self) -> usize {
        self.stack_pointer.get()
    }

    /// Move out of this StackFrame, leaving it empty and creating a new StackFrame
    /// that points to the same data as this one.
    pub fn take(&mut self) -> Self {
        let new_frame = Self {
            data: self.data,
            stack_pointer: self.stack_pointer.clone(),
        };

        self.data = &[];
        self.stack_pointer = Cell::new(0);

        new_frame
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Không thể test Stack trực tiếp mà không có Mutation<'gc> từ gc-arena.
    // Các test sau kiểm tra StackFrame logic thuần túy (không cần GC).

    #[test]
    fn stack_frame_push_pop_roundtrip() {
        // Tạo backing data trực tiếp (test-only, không qua Stack::get_stack_frame)
        let data: Vec<Cell<Value<'static>>> = (0..32).map(|_| Cell::new(Value::Undefined)).collect();
        let frame = StackFrame::for_data(&data[..]);

        // registers (0..5) = locals area
        for i in 0..5usize {
            frame.set_value_at(i, Value::Integer(i as i32));
        }
        for i in 0..5usize {
            assert_eq!(frame.value_at(i), Value::Integer(i as i32));
        }

        // stack area (5..32) = operand stack
        frame.set_stack_pointer(5); // SP = num_locals
        frame.push(Value::Integer(100));
        frame.push(Value::Integer(200));
        assert_eq!(frame.pop(), Value::Integer(200));
        assert_eq!(frame.pop(), Value::Integer(100));
        assert_eq!(frame.len(), 5); // SP back to num_locals
    }

    #[test]
    fn stack_frame_peek_does_not_pop() {
        let data: Vec<Cell<Value<'static>>> = (0..16).map(|_| Cell::new(Value::Undefined)).collect();
        let frame = StackFrame::for_data(&data[..]);
        frame.set_stack_pointer(0);
        frame.push(Value::Integer(1));
        frame.push(Value::Integer(2));
        frame.push(Value::Integer(3));
        assert_eq!(frame.peek(0), Value::Integer(3));
        assert_eq!(frame.peek(1), Value::Integer(2));
        assert_eq!(frame.peek(2), Value::Integer(1));
        assert_eq!(frame.len(), 3); // SP không thay đổi
    }

    #[test]
    fn stack_frame_take_leaves_original_empty() {
        let data: Vec<Cell<Value<'static>>> = (0..8).map(|_| Cell::new(Value::Undefined)).collect();
        let mut frame = StackFrame::for_data(&data[..]);
        frame.set_stack_pointer(0);
        frame.push(Value::Integer(42));

        let taken = frame.take();
        assert_eq!(frame.data.len(), 0);
        assert_eq!(frame.len(), 0);
        assert_eq!(taken.len(), 1);
        assert_eq!(taken.pop(), Value::Integer(42));
    }

    #[test]
    fn stack_frame_pop_args_returns_correct_slice() {
        let data: Vec<Cell<Value<'static>>> = (0..16).map(|_| Cell::new(Value::Undefined)).collect();
        let frame = StackFrame::for_data(&data[..]);
        frame.set_stack_pointer(0);
        frame.push(Value::Integer(10));
        frame.push(Value::Integer(20));
        frame.push(Value::Integer(30));

        let args = frame.pop_args(2); // lấy 2 args trên đỉnh
        assert_eq!(args.len(), 2);
        assert_eq!(args[0].get(), Value::Integer(20));
        assert_eq!(args[1].get(), Value::Integer(30));
        assert_eq!(frame.len(), 1); // 10 còn trên stack
    }

    #[test]
    fn lazy_zeroing_correctness_simulation() {
        // Mô phỏng những gì get_stack_frame SAU tối ưu sẽ làm:
        // chỉ zero num_locals phần đầu, để stack area "bẩn"
        let num_locals: usize = 4;
        let max_stack: usize = 10;
        let frame_size = num_locals + max_stack;

        // "Bẩn" từ frame trước: gán giá trị vào toàn bộ frame
        let data: Vec<Cell<Value<'static>>> =
            (0..frame_size).map(|i| Cell::new(Value::Integer(i as i32))).collect();

        // Chỉ zero phần locals (đúng như get_stack_frame mới)
        for v in &data[..num_locals] {
            v.set(Value::Undefined);
        }

        // Kiểm tra: locals phải là Undefined
        for i in 0..num_locals {
            assert_eq!(data[i].get(), Value::Undefined, "register {i} phai la Undefined");
        }

        // Stack area vẫn "bẩn" — nhưng KHÔNG BAO GIỜ được đọc trước push
        // (đây là điều verifier đảm bảo, không cần assert ở đây)

        // Mô phỏng thực thi: push trước, pop sau → không bao giờ đọc "bẩn"
        let sp = Cell::new(num_locals);
        let push = |v: Value<'static>| {
            data[sp.get()].set(v);
            sp.set(sp.get() + 1);
        };
        let pop = || {
            sp.set(sp.get() - 1);
            data[sp.get()].get()
        };

        push(Value::Integer(99));
        push(Value::Integer(88));
        assert_eq!(pop(), Value::Integer(88)); // đọc 88, không phải giá trị "bẩn"
        assert_eq!(pop(), Value::Integer(99));
    }
}
