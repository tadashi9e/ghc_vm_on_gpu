// =====================================================================
// GHC GPU VM Kernel (32-bit Tagged Word + Unified Heap Architecture)
// - Unified Heap: REF (1w), LIST (2w), STRUCT (1+N w); INT/ATOM immediate
// - Fixed Context Registers: reg_file[ctx_id * 24 + r]
// =====================================================================

#define STATE_FREE    0
#define STATE_READY   1
#define STATE_SUSPEND 2
#define STATE_SPAWNED 3

#define PC_DONE          -1
#define PC_FAIL          -2
#define PC_ERROR_NO_CTX  -10
#define PC_ERROR_NO_VARS -11
#define PC_ERROR_NO_HEAP -12

#define FRAME_SIZE 24

// Tagged Word Layout: [31..3: payload (29-bit signed)] [2..0: tag (3-bit)]
#define TAG_MASK      0x7
#define TAG_SHIFT     3

#define TAG_REF       0
#define TAG_INT       1
#define TAG_ATOM      2
#define TAG_LIST      3
#define TAG_STRUCT    4
#define TAG_UNBOUND   5
#define TAG_HDR       6
#define TAG_FORWARDED 7

#define FID_NIL       0
#define FID_CONS      11

#define GET_TAG(w)      ((w) & TAG_MASK)
#define GET_VAL(w)      ((w) >> TAG_SHIFT)

#define INT29_MIN  (-268435456)  // -2^28
#define INT29_MAX  (268435455)   //  2^28 - 1

#define IS_INT29(n) ((long)(n) >= INT29_MIN && (long)(n) <= INT29_MAX)

#define MAKE_INT(n)     ((int)((((uint)(n) & 0x1FFFFFFFu) << TAG_SHIFT) | (uint)TAG_INT))
#define MAKE_REF(p)     ((int)((((uint)(p) & 0x1FFFFFFFu) << TAG_SHIFT) | (uint)TAG_REF))
#define MAKE_ATOM(a)    ((int)((((uint)(a) & 0x1FFFFFFFu) << TAG_SHIFT) | (uint)TAG_ATOM))
#define MAKE_LIST(p)    ((int)((((uint)(p) & 0x1FFFFFFFu) << TAG_SHIFT) | (uint)TAG_LIST))
#define MAKE_STRUCT(p)  ((int)((((uint)(p) & 0x1FFFFFFFu) << TAG_SHIFT) | (uint)TAG_STRUCT))
#define MAKE_UNBOUND(p) ((int)((((uint)(p) & 0x1FFFFFFFu) << TAG_SHIFT) | (uint)TAG_UNBOUND))
#define MAKE_FWD(p)     ((int)((((uint)(p) & 0x1FFFFFFFu) << TAG_SHIFT) | (uint)TAG_FORWARDED))

#define MAKE_STRUCT_HDR(fid, arity) ((((arity) & 0xFF) << 24) | (((fid) & 0x1FFFFF) << 3) | TAG_HDR)
#define GET_HDR_ARITY(hdr)          (((uint)(hdr) >> 24) & 0xFF)
#define GET_HDR_FID(hdr)            (((hdr) >> 3) & 0x1FFFFF)

// Micro-instructions
#define OP_ENTER        1
#define OP_SPAWN        2
#define OP_JUMP         3
#define OP_SUSPEND      4
#define OP_MATCH_INT    5
#define OP_MATCH_NIL    6
#define OP_MATCH_LIST   7
#define OP_CMP          8
#define OP_PUT_INT      9
#define OP_PUT_NIL     10
#define OP_MAKE_LIST   11
#define OP_UNIFY       12
#define OP_ADD         13
#define OP_SUB         14
#define OP_MUL         15
#define OP_UNIFY_NODE  16
#define OP_DIV         17
#define OP_MOD         18
#define OP_MATCH_STRUCT 19
#define OP_GET_ARG     20
#define OP_MAKE_STRUCT 21
#define OP_SET_ARG     22
#define OP_CMP_I       23
#define OP_ADD_I       24
#define OP_SUB_I       25
#define OP_MUL_I       26
#define OP_DIV_I       27
#define OP_MOD_I       28
#define OP_PUT_VAR     29

#define CMP_LT 0
#define CMP_LE 1
#define CMP_GT 2
#define CMP_GE 3
#define CMP_EQ 4
#define CMP_NE 5

// ---------------------------------------------------------------------
// Dereference (follows REF chains within Unified Heap)
// ---------------------------------------------------------------------
inline int deref(int word, __global int* restrict heap) {
  int steps = 0;
  while (GET_TAG(word) == TAG_REF && steps < 65536) {
    int ptr = GET_VAL(word);
    if (ptr < 0) break;
    int next = atomic_add(&heap[ptr], 0);
    if (GET_TAG(next) == TAG_UNBOUND) break;
    if (next == word) break; // Self-reference = unbound variable
    word = next;
    steps++;
  }
  return word;
}

// ---------------------------------------------------------------------
// Allocators
// ---------------------------------------------------------------------
inline int alloc_ctx(__global const int* restrict free_ctx_pool,
                     __global int*       restrict free_ctx_cur,
                     const int                    free_ctx_cnt,
                     __global int*       restrict ctx_alloc_ptr,
                     const int                    max_ctx) {
  if (atomic_add(free_ctx_cur, 0) < free_ctx_cnt) {
    int p_idx = atomic_add(free_ctx_cur, 1);
    if (p_idx < free_ctx_cnt) {
      return free_ctx_pool[p_idx];
    }
  }
  int idx = atomic_add(ctx_alloc_ptr, 1);
  if (idx >= max_ctx) return -1;
  return idx;
}

inline int alloc_heap_words(__global int* restrict heap_alloc_ptr,
                            const int              n_words,
                            const int              max_heap) {
  int idx = atomic_add(heap_alloc_ptr, n_words);
  if (idx + n_words > max_heap) return -1;
  return idx;
}

// ---------------------------------------------------------------------
// Main VM Execution Kernel (1 step per work-item)
// ---------------------------------------------------------------------
__kernel void vm_step_micro(
    const int                    step,
    __global int*       restrict ctx_state,
    __global int*       restrict ctx_pc,
    __global int*       restrict ctx_susp_flag,
    __global int*       restrict ctx_tpl_base,
    __global const int* restrict free_ctx_pool,
    __global int*       restrict free_ctx_cur,
    const int                    free_ctx_cnt,
    __global int*       restrict ctx_alloc_ptr,
    const int                    max_ctx,
    __global int*       restrict heap,
    __global int*       restrict heap_alloc_ptr,
    const int                    max_heap,
    __global int*       restrict reg_file,
    __global const int* restrict inst_op,
    __global const int* restrict inst_a0,
    __global const int* restrict inst_a1,
    __global const int* restrict inst_out,
    __global const int* restrict inst_ok,
    __global const int* restrict inst_fail,
    __global const int* restrict arg_tpl_pool,
    __global const int* restrict const_pool,
    __global int*       restrict status_flag,
    __global int*       restrict active_flag) {
#define READ_REG(idx)        atomic_add(&reg_file[idx], 0)
#define WRITE_REG(idx, val)  atomic_xchg(&reg_file[idx], (val))

#define READ_HEAP(idx)       atomic_add(&heap[idx], 0)
#define WRITE_HEAP(idx, val) atomic_xchg(&heap[idx], (val))
  int i = get_global_id(0);
  if (i >= max_ctx) return;

  int state = atomic_add(&ctx_state[i], 0);
  if (state == STATE_FREE) return;

  if (atomic_add(status_flag, 0) < 0) {
    atomic_xchg(&ctx_state[i], STATE_FREE);
    return;
  }

  if (state == STATE_SPAWNED) {
    atomic_xchg(&ctx_state[i], STATE_READY);
    atomic_or(active_flag, 1);
    return;
  }

  if (state == STATE_SUSPEND) {
    atomic_xchg(&ctx_state[i], STATE_READY);
    state = STATE_READY;
  }

  const int pc = atomic_add(&ctx_pc[i], 0);
  if (pc < 0) return;

  const int reg_base = i * FRAME_SIZE;

  const int op   = inst_op[pc];
  const int a0   = inst_a0[pc];
  const int a1   = inst_a1[pc];
  const int out  = inst_out[pc];
  const int ok   = inst_ok[pc];
  const int fail = inst_fail[pc];

  int next_pc = PC_DONE;

  // -----------------------------------------------------------------
  // 1. Control & Register Setup
  // -----------------------------------------------------------------
  if (op == OP_ENTER) {
    const int num_vars = a0;
    const int arity    = a1;
    const int tpl_base = ctx_tpl_base[i];

    if (num_vars > FRAME_SIZE) {
      atomic_min(status_flag, PC_ERROR_NO_VARS);
      atomic_xchg(&ctx_state[i], STATE_FREE);
      return;
    }

    // Apply argument template into temporary buffer to avoid overwrite collisions
    int tmp_args[FRAME_SIZE];
    for (int a = 0; a < arity; ++a) {
      if (tpl_base >= 0) {
        int spec = arg_tpl_pool[tpl_base + a];
        tmp_args[a] = (spec >= 0) ? READ_REG(reg_base + spec)
            : const_pool[-spec - 1];
      } else {
        tmp_args[a] = READ_REG(reg_base + a);
      }
    }
    for (int a = 0; a < arity; ++a) {
      WRITE_REG(reg_base + a, tmp_args[a]);
    }

    // Allocate 1-word unbound variable cells on Unified Heap for local variables
    for (int v = arity; v < num_vars; ++v) {
      const int ptr = alloc_heap_words(heap_alloc_ptr, 1, max_heap);
      if (ptr < 0) {
        atomic_min(status_flag, PC_ERROR_NO_HEAP);
        atomic_xchg(&ctx_state[i], STATE_FREE);
        return;
      }
      WRITE_HEAP(ptr, MAKE_UNBOUND(ptr));
      WRITE_REG(reg_base + v, MAKE_REF(ptr));
    }
    for (int v = num_vars; v < FRAME_SIZE; ++v) {
      WRITE_REG(reg_base + v, MAKE_ATOM(FID_NIL));
    }

    ctx_tpl_base[i] = -1;
    next_pc         = ok;
  }
  else if (op == OP_SPAWN) {
    const int child = alloc_ctx(
        free_ctx_pool, free_ctx_cur, free_ctx_cnt, ctx_alloc_ptr, max_ctx);
    if (child < 0) {
      atomic_min(status_flag, PC_ERROR_NO_CTX);
      atomic_xchg(&ctx_state[i], STATE_FREE);
      return;
    }
    const int child_base = child * FRAME_SIZE;
    for (int r = 0; r < FRAME_SIZE; ++r) {
      WRITE_REG(child_base + r, READ_REG(reg_base + r));
    }
    atomic_xchg(&ctx_pc[child], a0);
    ctx_tpl_base[child]  = out;
    ctx_susp_flag[child] = 0;
    atomic_xchg(&ctx_state[child], STATE_SPAWNED);
    next_pc = ok;
  }
  else if (op == OP_JUMP) {
    ctx_tpl_base[i]  = out;
    ctx_susp_flag[i] = 0;
    next_pc          = a0;
  }
  else if (op == OP_SUSPEND) {
    if (ctx_susp_flag[i] != 0) {
      ctx_susp_flag[i] = 0;
      atomic_xchg(&ctx_pc[i], a0);
      atomic_xchg(&ctx_state[i], STATE_SUSPEND);
      atomic_or(active_flag, 1);
      return;
    } else {
      next_pc = (ok >= 0) ? ok : PC_FAIL;
    }
  }

  // -----------------------------------------------------------------
  // 2. Guard Matching & Arithmetic
  // -----------------------------------------------------------------
  else if (op == OP_MATCH_INT) {
    const int u = deref(READ_REG(reg_base + a0), heap);
    if (GET_TAG(u) == TAG_REF) {
      ctx_susp_flag[i] = 1;
      next_pc = fail;
    } else if (GET_TAG(u) == TAG_INT && GET_VAL(u) == a1) {
      next_pc = ok;
    } else {
      next_pc = fail;
    }
  }
  else if (op == OP_MATCH_NIL) {
    const int u = deref(READ_REG(reg_base + a0), heap);
    if (GET_TAG(u) == TAG_REF) {
      ctx_susp_flag[i] = 1;
      next_pc = fail;
    } else if (GET_TAG(u) == TAG_ATOM && GET_VAL(u) == FID_NIL) {
      next_pc = ok;
    } else {
      next_pc = fail;
    }
  }
  else if (op == OP_MATCH_LIST) {
    const int u = deref(READ_REG(reg_base + a0), heap);
    if (GET_TAG(u) == TAG_REF) {
      ctx_susp_flag[i] = 1;
      next_pc = fail;
    } else if (GET_TAG(u) == TAG_LIST) {
      const int ptr = GET_VAL(u);
      if (a1 >= 0)
        WRITE_REG(reg_base + a1, READ_HEAP(ptr));
      if (out >= 0)
        WRITE_REG(reg_base + out, READ_HEAP(ptr + 1));
      next_pc = ok;
    } else {
      next_pc = fail;
    }
  }
  else if (op == OP_MATCH_STRUCT) {
    const int u = deref(READ_REG(reg_base + a0), heap);
    if (GET_TAG(u) == TAG_REF) {
      ctx_susp_flag[i] = 1;
      next_pc = fail;
    } else if (GET_TAG(u) == TAG_STRUCT) {
      const int ptr = GET_VAL(u);
      const int hdr = READ_HEAP(ptr);
      if (GET_HDR_FID(hdr) == a1 && GET_HDR_ARITY(hdr) == out) {
        next_pc = ok;
      } else {
        next_pc = fail;
      }
    } else {
      next_pc = fail;
    }
  }
  else if (op == OP_GET_ARG) {
    const int u = deref(READ_REG(reg_base + a0), heap);
    if (GET_TAG(u) == TAG_STRUCT) {
      const int ptr = GET_VAL(u);
      WRITE_REG(reg_base + out, READ_HEAP(ptr + 1 + a1));
      next_pc = ok;
    } else if (GET_TAG(u) == TAG_LIST && a1 < 2) {
      const int ptr = GET_VAL(u);
      WRITE_REG(reg_base + out, READ_HEAP(ptr + a1));
      next_pc = ok;
    } else {
      next_pc = fail;
    }
  }
  else if (op == OP_CMP || op == OP_CMP_I) {
    if (op == OP_CMP_I && !IS_INT29(a1)) {
      next_pc = fail;
    } else {
      const int u = deref(READ_REG(reg_base + a0), heap);
      const int v = (op == OP_CMP_I)
          ? MAKE_INT(a1) : deref(READ_REG(reg_base + a1), heap);
      if (GET_TAG(u) == TAG_REF || GET_TAG(v) == TAG_REF) {
        ctx_susp_flag[i] = 1;
        next_pc = fail;
      } else if (GET_TAG(u) == TAG_INT && GET_TAG(v) == TAG_INT) {
        const int x = GET_VAL(u);
        const int y = GET_VAL(v);
        bool cond = false;
        if (out == CMP_LT) cond = (x <  y);
        if (out == CMP_LE) cond = (x <= y);
        if (out == CMP_GT) cond = (x >  y);
        if (out == CMP_GE) cond = (x >= y);
        if (out == CMP_EQ) cond = (x == y);
        if (out == CMP_NE) cond = (x != y);
        next_pc = cond ? ok : fail;
      } else {
        next_pc = fail;
      }
    }
  }
  // -----------------------------------------------------------------
  // 3. Term Construction & Unification
  // -----------------------------------------------------------------
  else if (op == OP_PUT_VAR) {
    int ptr = alloc_heap_words(heap_alloc_ptr, 1, max_heap);
    if (ptr < 0) {
      atomic_min(status_flag, PC_ERROR_NO_HEAP);
      atomic_xchg(&ctx_state[i], STATE_FREE);
      return;
    }
    WRITE_HEAP(ptr, MAKE_UNBOUND(ptr));
    WRITE_REG(reg_base + out, MAKE_REF(ptr));
    next_pc = ok;
  }
  else if (op == OP_PUT_INT) {
    if (!IS_INT29(a0)) {
      next_pc = fail;
    } else {
      WRITE_REG(reg_base + out, MAKE_INT(a0));
      next_pc = ok;
    }
  }
  else if (op == OP_PUT_NIL) {
    WRITE_REG(reg_base + out, MAKE_ATOM(FID_NIL));
    next_pc = ok;
  }
  else if (op == OP_MAKE_LIST) {
    const int ptr = alloc_heap_words(heap_alloc_ptr, 2, max_heap);
    if (ptr < 0) {
      atomic_min(status_flag, PC_ERROR_NO_HEAP);
      atomic_xchg(&ctx_state[i], STATE_FREE);
      return;
    }
    WRITE_HEAP(ptr,     READ_REG(reg_base + a0));
    WRITE_HEAP(ptr + 1, READ_REG(reg_base + a1));
    WRITE_REG(reg_base + out, MAKE_LIST(ptr));
    next_pc = ok;
  }
  else if (op == OP_MAKE_STRUCT) {
    const int arity = a1;
    if (arity == 0) {
      WRITE_REG(reg_base + out, MAKE_ATOM(a0));
      next_pc = ok;
    } else {
      const int ptr = alloc_heap_words(heap_alloc_ptr, 1 + arity, max_heap);
      if (ptr < 0) {
        atomic_min(status_flag, PC_ERROR_NO_HEAP);
        atomic_xchg(&ctx_state[i], STATE_FREE);
        return;
      }
      WRITE_HEAP(ptr, MAKE_STRUCT_HDR(a0, arity));
      for (int k = 0; k < arity; ++k) {
        WRITE_HEAP(ptr + 1 + k, MAKE_ATOM(FID_NIL));
      }
      WRITE_REG(reg_base + out, MAKE_STRUCT(ptr));
      next_pc = ok;
    }
  }
  else if (op == OP_SET_ARG) {
    const int u = deref(READ_REG(reg_base + a0), heap);
    if (GET_TAG(u) == TAG_STRUCT) {
      const int ptr = GET_VAL(u);
      WRITE_HEAP(ptr + 1 + a1, READ_REG(reg_base + out));
      next_pc = ok;
    } else {
      next_pc = fail;
    }
  }
  else if (op == OP_UNIFY || op == OP_UNIFY_NODE) {
    const int u = deref(READ_REG(reg_base + a0), heap);
    const int v = deref(READ_REG(reg_base + a1), heap);
    if (u == v) {
      next_pc = ok;
    } else {
      const int tu = GET_TAG(u);
      const int tv = GET_TAG(v);
      if (tu == TAG_REF || tv == TAG_REF) {
        if (tu == TAG_REF && tv == TAG_REF) {
          // Enforce acyclic binding: higher heap ptr -> lower heap ptr
          const int pu = GET_VAL(u);
          const int pv = GET_VAL(v);
          const int from_ptr = (pu > pv) ? pu : pv;
          const int to_word  = (pu > pv) ? v : u;
          const int exp_word = MAKE_UNBOUND(from_ptr);
          const int prev = atomic_cmpxchg(&heap[from_ptr], exp_word, to_word);
          if (prev == exp_word) {
            next_pc = ok;
          } else {
            atomic_or(active_flag, 1);
            return;
          }
        } else {
          const int var_word = (tu == TAG_REF) ? u : v;
          const int val_word = (tu == TAG_REF) ? v : u;
          const int ptr      = GET_VAL(var_word);
          const int exp_word = MAKE_UNBOUND(ptr);
          const int prev     = atomic_cmpxchg(&heap[ptr], exp_word, val_word);
          if (prev == var_word) {
            next_pc = ok;
          } else {
            atomic_or(active_flag, 1);
            return;
          }
        }
      } else if (tu == TAG_LIST && tv == TAG_LIST) {
        const int pu = GET_VAL(u);
        const int pv = GET_VAL(v);
        const int c_sub = alloc_ctx(
            free_ctx_pool, free_ctx_cur, free_ctx_cnt, ctx_alloc_ptr, max_ctx);
        if (c_sub < 0) {
          atomic_min(status_flag, PC_ERROR_NO_CTX);
          atomic_xchg(&ctx_state[i], STATE_FREE);
          return;
        }
        const int sub_base = c_sub * FRAME_SIZE;
        WRITE_REG(sub_base,     READ_HEAP(pu));
        WRITE_REG(sub_base + 1, READ_HEAP(pv));
        atomic_xchg(&ctx_pc[c_sub], 1);
        ctx_tpl_base[c_sub]  = -1;
        ctx_susp_flag[c_sub] = 0;
        atomic_xchg(&ctx_state[c_sub], STATE_SPAWNED);
        WRITE_REG(reg_base,     READ_HEAP(pu + 1));
        WRITE_REG(reg_base + 1, READ_HEAP(pv + 1));
        atomic_xchg(&ctx_pc[i], 1);
        atomic_or(active_flag, 1);
        return;
      } else if (tu == TAG_STRUCT && tv == TAG_STRUCT) {
        const int pu = GET_VAL(u);
        const int pv = GET_VAL(v);
        const int hu = READ_HEAP(pu);
        const int hv = READ_HEAP(pv);
        if (hu != hv) {
          next_pc = fail;
        } else {
          const int ar = GET_HDR_ARITY(hu);
          for (int k = 0; k < ar - 1; ++k) {
            const int c_sub = alloc_ctx(
                free_ctx_pool, free_ctx_cur, free_ctx_cnt, ctx_alloc_ptr, max_ctx);
            if (c_sub < 0) {
              atomic_min(status_flag, PC_ERROR_NO_CTX);
              atomic_xchg(&ctx_state[i], STATE_FREE);
              return;
            }
            int sub_base = c_sub * FRAME_SIZE;
            WRITE_REG(sub_base,     READ_HEAP(pu + 1 + k));
            WRITE_REG(sub_base + 1, READ_HEAP(pv + 1 + k));
            atomic_xchg(&ctx_pc[c_sub], 1);
            ctx_tpl_base[c_sub]  = -1;
            ctx_susp_flag[c_sub] = 0;
            atomic_xchg(&ctx_state[c_sub], STATE_SPAWNED);
          }
          WRITE_REG(reg_base,     READ_HEAP(pu + ar));
          WRITE_REG(reg_base + 1, READ_HEAP(pv + ar));
          atomic_xchg(&ctx_pc[i], 1);
          atomic_or(active_flag, 1);
          return;
        }
      } else {
        next_pc = fail;
      }
    }
  }
  else if (op == OP_ADD || op == OP_ADD_I ||
           op == OP_SUB || op == OP_SUB_I ||
           op == OP_MUL || op == OP_MUL_I ||
           op == OP_DIV || op == OP_DIV_I ||
           op == OP_MOD || op == OP_MOD_I) {
    const int is_imm =
        (op == OP_ADD_I || op == OP_SUB_I || op == OP_MUL_I ||
         op == OP_DIV_I || op == OP_MOD_I);
    if (is_imm && !IS_INT29(a1)) {
      next_pc = fail;
    } else {
      const int u = deref(READ_REG(reg_base + a0), heap);
      const int v =
          is_imm ? MAKE_INT(a1) : deref(READ_REG(reg_base + a1), heap);
      if (GET_TAG(u) == TAG_REF || GET_TAG(v) == TAG_REF) {
        atomic_xchg(&ctx_state[i], STATE_SUSPEND);
        atomic_or(active_flag, 1);
        return;
      }
      if (GET_TAG(u) != TAG_INT || GET_TAG(v) != TAG_INT) {
        next_pc = fail;
      } else {
        const int x = GET_VAL(u);
        const int y = GET_VAL(v);
        if ((op == OP_DIV || op == OP_DIV_I ||
             op == OP_MOD || op == OP_MOD_I) && y == 0) {
          next_pc = fail;
        } else {
          long res = 0L;
          if (op == OP_ADD || op == OP_ADD_I) res = x + y;
          else if (op == OP_SUB || op == OP_SUB_I) res = x - y;
          else if (op == OP_MUL || op == OP_MUL_I) res = ((long)x) * y;
          else if (op == OP_DIV || op == OP_DIV_I) res = x / y;
          else if (op == OP_MOD || op == OP_MOD_I) res = x % y;
          if (!IS_INT29(res)) {
            next_pc = fail;
          } else {
            const int res_word = MAKE_INT((int)res);
            const int dst = deref(READ_REG(reg_base + out), heap);
            if (GET_TAG(dst) == TAG_REF) {
              const int ptr  = GET_VAL(dst);
              const int exp_word = MAKE_UNBOUND(ptr);
              const int prev = atomic_cmpxchg(&heap[ptr], exp_word, res_word);
              if (prev == exp_word) {
                next_pc = ok;
              } else {
                const int bound = deref(prev, heap);
                next_pc = (bound == res_word) ? ok : fail;
              }
            } else {
              next_pc = (dst == res_word) ? ok : fail;
            }
          }
        }
      }
    }
  }
  // -----------------------------------------------------------------
  // 4. State Transition
  // -----------------------------------------------------------------
  if (next_pc == PC_DONE) {
    atomic_xchg(&ctx_state[i], STATE_FREE);
  } else if (next_pc == PC_FAIL) {
    if (atomic_cmpxchg(&status_flag[0], 0, PC_FAIL) == 0) {
      status_flag[1] = i;
      status_flag[2] = pc;
      status_flag[3] = op;
      status_flag[4] = deref(READ_REG(reg_base + a0), heap);
      status_flag[5] = deref(READ_REG(reg_base + a1), heap);
      status_flag[6] = deref(READ_REG(reg_base + out), heap);
    }
    // atomic_min(status_flag, PC_FAIL);
    atomic_xchg(&ctx_state[i], STATE_FREE);
  } else {
    atomic_xchg(&ctx_pc[i], next_pc);
    atomic_or(active_flag, 1);
  }
}

// =====================================================================
// Parallel Wait-Free Copying GC Kernels
//   1. gc_copy_roots : Parallel root forwarding across all contexts
//   2. gc_scan_wave  : Parallel BFS wavefront scan over new_heap
// =====================================================================

#define READ_OLD_HEAP(idx)       atomic_add(&old_heap[idx], 0)
#define READ_NEW_HEAP(idx)       atomic_add(&new_heap[idx], 0)
#define WRITE_OLD_HEAP(idx, val) atomic_xchg(&old_heap[idx], (val))
#define WRITE_NEW_HEAP(idx, val) atomic_xchg(&new_heap[idx], (val))

// Wait-Free Parallel Forwarding (marks object start positions in obj_marks)
inline int gc_forward_word_parallel(int word,
                                    __global int* restrict old_heap,
                                    __global int* restrict new_heap,
                                    __global int* restrict obj_marks,
                                    __global int* restrict to_ptr,
                                    const int              max_heap) {
  // 1. Path-compress bound variable chains directly on old_heap
  int steps = 0;
  while (GET_TAG(word) == TAG_REF && steps < 65536) {
    const int ptr = GET_VAL(word);
    if (ptr < 0 || ptr >= max_heap) break;
    const int cell = READ_OLD_HEAP(ptr);
    const int t = GET_TAG(cell);
    if (t == TAG_UNBOUND || t == TAG_FORWARDED) break;
    word = cell;
    steps++;
  }

  const int tag = GET_TAG(word);
  if (tag != TAG_REF && tag != TAG_LIST && tag != TAG_STRUCT) {
    return word; // TAG_INT, TAG_ATOM are immediate
  }

  const int old_ptr = GET_VAL(word);
  if (old_ptr < 0 || old_ptr >= max_heap) return word;

  for (;;) {
    const int first_word = READ_OLD_HEAP(old_ptr);
    if (GET_TAG(first_word) == TAG_FORWARDED) {
      const int fwd_ptr = GET_VAL(first_word);
      if (tag == TAG_REF)  return MAKE_REF(fwd_ptr);
      if (tag == TAG_LIST) return MAKE_LIST(fwd_ptr);
      return MAKE_STRUCT(fwd_ptr);
    }

    int n_words = 1;
    if (tag == TAG_LIST) {
      n_words = 2;
    } else if (tag == TAG_STRUCT) {
      n_words = 1 + GET_HDR_ARITY(first_word);
    }

    // Speculatively allocate slot in new_heap
    const int new_ptr = atomic_add(to_ptr, n_words);
    int mark = (tag == TAG_REF) ? 1 : ((tag == TAG_LIST) ? 2 : 3);
    atomic_xchg(&obj_marks[new_ptr], mark);
    for (int k = 1; k < n_words; ++k) {
      atomic_xchg(&obj_marks[new_ptr + k], 0);
    }

    if (tag == TAG_REF) {
      WRITE_NEW_HEAP(new_ptr, MAKE_UNBOUND(new_ptr));
    } else if (tag == TAG_LIST) {
      WRITE_NEW_HEAP(new_ptr,     first_word);
      WRITE_NEW_HEAP(new_ptr + 1, READ_OLD_HEAP(old_ptr + 1));
    } else {
      WRITE_NEW_HEAP(new_ptr, first_word);
      for (int k = 1; k < n_words; ++k) {
        WRITE_NEW_HEAP(new_ptr + k, READ_OLD_HEAP(old_ptr + k));
      }
    }

    // Atomically publish forwarding pointer to old_heap[old_ptr]
    const int fwd_word = MAKE_FWD(new_ptr);
    const int prev = atomic_cmpxchg(&old_heap[old_ptr], first_word, fwd_word);
    if (prev == first_word) {
      if (tag == TAG_REF)  return MAKE_REF(new_ptr);
      if (tag == TAG_LIST) return MAKE_LIST(new_ptr);
      return MAKE_STRUCT(new_ptr);
    } else {
      // Lost the race: mark speculative slots as 0 (padding) and retry to read winner
      atomic_xchg(&obj_marks[new_ptr], 0);
      for (int k = 0; k < n_words; ++k) {
        WRITE_NEW_HEAP(new_ptr + k, MAKE_UNBOUND(new_ptr + k));
      }
    }
  }
}

// ---------------------------------------------------------------------
// Kernel 1: Parallel Root Forwarding (1 work-item per context slot)
// ---------------------------------------------------------------------
__kernel void gc_copy_roots(
    const int              num_query_vars,
    __global int* restrict query_var_words,
    const int              ctx_used,
    __global int* restrict ctx_state,
    __global int* restrict reg_file,
    __global int* restrict old_heap,
    __global int* restrict new_heap,
    __global int* restrict obj_marks,
    __global int* restrict to_ptr,
    const int              max_heap) {
  const int gid = get_global_id(0);

  // Thread 0 forwards query root variables
  if (gid == 0) {
    for (int q = 0; q < num_query_vars; ++q) {
      query_var_words[q] = gc_forward_word_parallel(
          query_var_words[q], old_heap, new_heap, obj_marks, to_ptr, max_heap);
    }
  }

  // Every thread processes its own context's 24 registers in parallel
  if (gid < ctx_used) {
    if (atomic_add(&ctx_state[gid], 0) != STATE_FREE) {
      const int base = gid * FRAME_SIZE;
      for (int r = 0; r < FRAME_SIZE; ++r) {
        const int w = READ_REG(base + r);
        const int tag = GET_TAG(w);
        if (tag == TAG_REF || tag == TAG_LIST || tag == TAG_STRUCT) {
          WRITE_REG(base + r, gc_forward_word_parallel(
              w, old_heap, new_heap, obj_marks, to_ptr, max_heap));
        }
      }
    }
  }
}

// ---------------------------------------------------------------------
// Kernel 2: Parallel BFS Wavefront Scan (scans [scan_begin, scan_end))
// ---------------------------------------------------------------------
__kernel void gc_scan_wave(
    const int              scan_begin,
    const int              scan_end,
    __global int* restrict old_heap,
    __global int* restrict new_heap,
    __global int* restrict obj_marks,
    __global int* restrict to_ptr,
    const int              max_heap) {
  const int pos = scan_begin + get_global_id(0);
  if (pos >= scan_end) return;

  const int mark = atomic_add(&obj_marks[pos], 0);
  if (mark <= 1) return;

  // check scannable
  if (atomic_cmpxchg(&obj_marks[pos], mark, 0) != mark) return;

  if (mark == 2) {
    // LIST object: scan Head, and follow un-scanned Tail chain up to 64 hops
    int cur = pos;
    for (int hop = 0; hop < 64; ++hop) {
      const int w0 = READ_NEW_HEAP(cur);
      const int w1 = READ_NEW_HEAP(cur + 1);
      WRITE_NEW_HEAP(cur, gc_forward_word_parallel(w0, old_heap, new_heap, obj_marks, to_ptr, max_heap));
      const int fwd_tail = gc_forward_word_parallel(w1, old_heap, new_heap, obj_marks, to_ptr, max_heap);
      WRITE_NEW_HEAP(cur + 1, fwd_tail);

      if (hop + 1 < 64 && GET_TAG(fwd_tail) == TAG_LIST) {
        const int next_pos = GET_VAL(fwd_tail);
        if (atomic_cmpxchg(&obj_marks[next_pos], 2, 0) == 2) {
          cur = next_pos;
          continue;
        }
      }
      break;
    }
  } else if (mark == 3) {
    // STRUCT object: scan arity arguments starting at pos + 1
    const int hdr = READ_NEW_HEAP(pos);
    const int ar  = GET_HDR_ARITY(hdr);
    for (int k = 0; k < ar; ++k) {
      const int wk = READ_NEW_HEAP(pos + 1 + k);
      WRITE_NEW_HEAP(pos + 1 + k, gc_forward_word_parallel(wk, old_heap, new_heap, obj_marks, to_ptr, max_heap));
    }
  }
}

// =====================================================================
// Reclaim Freed Contexts into free_ctx_pool
// =====================================================================
__kernel void gc_repack_contexts(
    const int              ctx_used,
    __global int* restrict ctx_state,
    __global int* restrict free_ctx_pool,
    __global int* restrict free_ctx_cnt) {
  const int i = get_global_id(0);
  if (i < ctx_used) {
    if (atomic_add(&ctx_state[i], 0) == STATE_FREE) {
      int pos = atomic_add(free_ctx_cnt, 1);
      free_ctx_pool[pos] = i;
    }
  }
}
