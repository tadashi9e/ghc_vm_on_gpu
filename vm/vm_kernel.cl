// =====================================================================
// ghc_vm_on_gpu Kernel (32-Hop Mark & GPU-Resident Atomic Compaction)
// =====================================================================

#define STATE_FREE    0
#define STATE_READY   1
#define STATE_SUSPEND 2
#define STATE_SPAWNED 3

#define PC_DONE      -1
#define PC_FAIL      -2
#define PC_ERROR_NO_CTX -10
#define PC_ERROR_NO_VARS -11
#define PC_ERROR_NO_HEAP -12

#define FRAME_SIZE   24

// Micro Op-Code definition (1 .. 22)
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

#define TAG_VAR       0
#define TAG_INT       1
#define TAG_STRUCT    2
#define TAG_FORWARDED 99

#define FID_NIL      10
#define FID_CONS     11

// ---------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------

#define DEBUG_FAIL
//  printf("step=%d: FAIL at line %d, ctx=%d, pc=%d, op=%d, a0=%d, a1=%d out=%d\n", \
//         step, __LINE__, i, pc, op, a0, a1, out)

inline int deref(int node,
                 __global       int* restrict term_tag,
                 __global       int* restrict term_val,
                 __global       int* restrict env_bind) {
  int steps = 0;
  while (node >= 0 && atomic_add(&term_tag[node], 0) == TAG_VAR) {
    if (steps >= 65536) {
      printf("too deep reference\n");
      break;
    }
    int var_id = atomic_add(&term_val[node], 0);
    if (var_id < 0) break;
    int bound = atomic_add(&env_bind[var_id], 0);
    if (bound < 0 || bound == node) break;
    node = bound;
    steps++;
  }
  return node;
}

// Allocation (context)
inline int alloc_ctx(__global const int* restrict free_ctx_pool,
                     __global int*       restrict free_ctx_cur,
                     const int                    free_ctx_cnt,
                     __global int*       restrict ctx_alloc_ptr,
                     const int                    max_ctx) {
  if (*free_ctx_cur < free_ctx_cnt) {
    int p_idx = atomic_add(free_ctx_cur, 1);
    if (p_idx < free_ctx_cnt) {
      return free_ctx_pool[p_idx];
    }
  }
  int idx = atomic_add(ctx_alloc_ptr, 1);
  if (idx >= max_ctx) return -1;
  return idx;
}

// Allocation (heap)
inline int alloc_heap(__global int*       restrict heap_alloc_ptr,
                      const int                    max_heap) {
  const int idx = atomic_add(heap_alloc_ptr, 1);
  if (idx >= max_heap) return -1;
  return idx;
}

// Allocation (frame)
// alloc_frame 内: L1/L2書き込み順序逆転を防ぐため、冗長な非アトミック初期化を削除
inline int alloc_frame(__global const int* restrict free_var_pool,
                       __global int*       restrict free_var_cur,
                       const int                    free_var_cnt,
                       __global int*       restrict var_to_node,
                       __global int*       restrict var_alloc_ptr,
                       __global int*       restrict frame_mark,
                       const int                    max_vars) {
  int fp = -1;
  if (atomic_add(free_var_cur, 0) < free_var_cnt) {
    int p_idx = atomic_add(free_var_cur, 1);
    if (p_idx < free_var_cnt) {
      fp = free_var_pool[p_idx];
    }
  }
  if (fp < 0) {
    int raw = atomic_add(var_alloc_ptr, FRAME_SIZE);
    fp = ((raw + FRAME_SIZE - 1) / FRAME_SIZE) * FRAME_SIZE;
    if (fp + FRAME_SIZE >= max_vars) return -1;
  }
  atomic_xchg(&frame_mark[fp / FRAME_SIZE], 1);
  return fp;
}

// ---------------------------------------------------------------------
// Micro operation executor
// ---------------------------------------------------------------------
__kernel void vm_step_micro(
    // context array & pool
    const int                    step,
    __global int*       restrict ctx_state,
    __global int*       restrict ctx_pc,
    __global int*       restrict ctx_fp,
    __global int*       restrict ctx_susp_flag,
    __global int*       restrict ctx_tpl_base,
    __global const int* restrict free_ctx_pool,
    __global int*       restrict free_ctx_cur,
    const int                    free_ctx_cnt,
    __global int*       restrict ctx_alloc_ptr,
    const int                    max_ctx,

    // term array & pool
    __global int*       restrict term_tag,
    __global int*       restrict term_val,
    __global int*       restrict term_arity,
    __global int*       restrict term_arg0,
    __global int*       restrict term_arg1,
    __global int*       restrict term_arg2,
    __global int*       restrict term_arg3,
    __global int*       restrict heap_alloc_ptr,
    const int                    max_heap,

    // variable array & pool
    __global int*       restrict env_bind,
    __global int*       restrict var_to_node,
    __global const int* restrict free_var_pool,
    __global int*       restrict free_var_cur,
    const int                    free_var_cnt,
    __global int*       restrict var_alloc_ptr,
    const int                    max_vars,

    // micro operation table (Read-Only)
    __global const int* restrict inst_op,
    __global const int* restrict inst_a0,
    __global const int* restrict inst_a1,
    __global const int* restrict inst_out,
    __global const int* restrict inst_ok,
    __global const int* restrict inst_fail,
    __global const int* restrict arg_tpl_pool,

    // global flags
    __global int*       restrict status_flag,
    __global int*       restrict active_flag,
    __global int*       restrict frame_mark) {
  int i = get_global_id(0);
  if (i >= max_ctx) return;

  int state = atomic_add(&ctx_state[i], 0);
  if (state == STATE_FREE) return;

  if (atomic_add(status_flag, 0) < 0) {  // FAIL & ERRORs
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

  int pc   = atomic_add(&ctx_pc[i], 0);
  int fp   = atomic_add(&ctx_fp[i], 0);
  if (pc < 0 || fp < 0 || fp + FRAME_SIZE > max_vars) return;
  int op   = inst_op[pc];
  int a0   = inst_a0[pc];
  int a1   = inst_a1[pc];
  int out  = inst_out[pc];
  int ok   = inst_ok[pc];
  int fail = inst_fail[pc];

  int next_pc = PC_DONE;

  // -----------------------------------------------------------------
  // 1. frame operations, control operations
  // -----------------------------------------------------------------
  if (op == OP_ENTER) {
    int num_vars = a0;
    int arity    = a1;
    int tpl_base = ctx_tpl_base[i];

    if (num_vars > FRAME_SIZE) {
      *status_flag = PC_ERROR_NO_VARS;
      atomic_xchg(&ctx_state[i], STATE_FREE);
      return;
    }
    int new_fp = alloc_frame(
        free_var_pool, free_var_cur, free_var_cnt, var_to_node, var_alloc_ptr,
        frame_mark, max_vars);
    if (new_fp < 0) {
      *status_flag = PC_ERROR_NO_VARS;
      atomic_xchg(&ctx_state[i], STATE_FREE);
      return;
    }

    for (int a = 0; a < arity; ++a) {
      int val = (tpl_base >= 0 && arg_tpl_pool[tpl_base + a] >= 0)
          ? atomic_add(&var_to_node[fp + arg_tpl_pool[tpl_base + a]], 0)
          : (tpl_base >= 0 ? (-arg_tpl_pool[tpl_base + a] - 1) : atomic_add(&var_to_node[fp + a], 0));
      atomic_xchg(&var_to_node[new_fp + a], val);
    }

    for (int v = arity; v < num_vars; ++v) {
      int g_var_id = new_fp + v;
      atomic_xchg(&env_bind[g_var_id], -1);
      int h_node = alloc_heap(heap_alloc_ptr, max_heap);
      if (h_node < 0) {
        *status_flag = PC_ERROR_NO_HEAP;
        atomic_xchg(&ctx_state[i], STATE_FREE);
        return;
      }
      term_tag[h_node]   = TAG_VAR;
      term_val[h_node]   = g_var_id;
      term_arity[h_node] = 0;
      atomic_xchg(&var_to_node[g_var_id], h_node);
    }
    for (int v = num_vars; v < FRAME_SIZE; ++v) {
      atomic_xchg(&var_to_node[new_fp + v], -1);
    }
    atomic_xchg(&ctx_fp[i], new_fp);
    ctx_tpl_base[i] = -1;
    next_pc         = ok;
  }
  else if (op == OP_SPAWN) {
    int child = alloc_ctx(free_ctx_pool, free_ctx_cur, free_ctx_cnt, ctx_alloc_ptr, max_ctx);
    if (child < 0) {
      *status_flag = PC_ERROR_NO_CTX;
      atomic_xchg(&ctx_state[i], STATE_FREE);
      return;
    }
    atomic_xchg(&ctx_pc[child], a0);
    atomic_xchg(&ctx_fp[child], fp);
    atomic_xchg(&ctx_tpl_base[child], out);
    atomic_xchg(&ctx_susp_flag[child], 0);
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
      if (ok >= 0) {
        next_pc = ok;
      } else {
        next_pc = PC_FAIL;
        DEBUG_FAIL;
      }
    }
  }

  // -----------------------------------------------------------------
  // 2. guard matching operations
  // -----------------------------------------------------------------
  else if (op == OP_MATCH_INT) {
    int u = deref(var_to_node[fp + a0], term_tag, term_val, env_bind);
    if (term_tag[u] == TAG_VAR) {
      ctx_susp_flag[i] = 1;
      next_pc = fail;
      DEBUG_FAIL;
    } else if (term_tag[u] == TAG_INT && term_val[u] == a1) {
      next_pc = ok;
    } else {
      next_pc = fail;
      DEBUG_FAIL;
    }
  }
  else if (op == OP_MATCH_NIL) {
    int u = deref(var_to_node[fp + a0], term_tag, term_val, env_bind);
    if (term_tag[u] == TAG_VAR) {
      ctx_susp_flag[i] = 1;
      next_pc = fail;
      DEBUG_FAIL;
    } else if (term_tag[u] == TAG_STRUCT && term_val[u] == FID_NIL) {
      next_pc = ok;
    } else {
      next_pc = fail;
      DEBUG_FAIL;
    }
  }
  else if (op == OP_MATCH_LIST) {
    int u = deref(var_to_node[fp + a0], term_tag, term_val, env_bind);
    if (term_tag[u] == TAG_VAR) {
      ctx_susp_flag[i] = 1;
      next_pc = fail;
      DEBUG_FAIL;
    } else if (term_tag[u] == TAG_STRUCT && term_val[u] == FID_CONS) {
      if (a1 >= 0)  var_to_node[fp + a1]  = term_arg0[u];
      if (out >= 0) var_to_node[fp + out] = term_arg1[u];
      next_pc = ok;
    } else {
      next_pc = fail;
      DEBUG_FAIL;
    }
  }
  else if (op == OP_CMP || op == OP_CMP_I) {
    const int u = deref(var_to_node[fp + a0], term_tag, term_val, env_bind);
    int v_tag;
    int v_val;
    if (op == OP_CMP_I) {
      v_tag = TAG_INT;
      v_val = a1;
    } else {
      const int v = deref(var_to_node[fp + a1],
                          term_tag, term_val, env_bind);
      v_tag = term_tag[v];
      v_val = term_val[v];
    }
    if (term_tag[u] == TAG_VAR || v_tag == TAG_VAR) {
      ctx_susp_flag[i] = 1;
      next_pc = fail;
      DEBUG_FAIL;
    } else if (term_tag[u] == TAG_INT && v_tag == TAG_INT) {
      const int x = term_val[u];
      const int y = v_val;
      bool cond = false;
      if (out == 0) cond = (x <  y);
      if (out == 1) cond = (x <= y);
      if (out == 2) cond = (x >  y);
      if (out == 3) cond = (x >= y);
      if (out == 4) cond = (x == y);
      if (out == 5) cond = (x != y);
      if (cond) {
        next_pc = ok;
      } else {
        next_pc = fail;
        DEBUG_FAIL;
      }
    } else {
      next_pc = fail;
      DEBUG_FAIL;
    }
  }
  else if (op == OP_MATCH_STRUCT) {
    int u = deref(var_to_node[fp + a0], term_tag, term_val, env_bind);
    if (term_tag[u] == TAG_VAR) {
      ctx_susp_flag[i] = 1;
      next_pc = fail;
      DEBUG_FAIL;
    } else if (term_tag[u] == TAG_STRUCT && term_val[u] == a1 && term_arity[u] == out) {
      next_pc = ok;
    } else {
      next_pc = fail;
      DEBUG_FAIL;
    }
  }
  else if (op == OP_GET_ARG) {
    int u = deref(var_to_node[fp + a0], term_tag, term_val, env_bind);
    int child = -1;
    if (a1 == 0) child = term_arg0[u];
    else if (a1 == 1) child = term_arg1[u];
    else if (a1 == 2) child = term_arg2[u];
    else if (a1 == 3) child = term_arg3[u];
    if (out >= 0) var_to_node[fp + out] = child;
    next_pc = ok;
  }
  // -----------------------------------------------------------------
  // 3. body operations
  // -----------------------------------------------------------------
  else if (op == OP_PUT_INT) {
    int h_node = alloc_heap(heap_alloc_ptr, max_heap);
    if (h_node < 0) {
      *status_flag = PC_ERROR_NO_HEAP;
      atomic_xchg(&ctx_state[i], STATE_FREE);
      return;
    }
    term_tag[h_node]   = TAG_INT;
    term_val[h_node]   = a0;
    term_arity[h_node] = 0;
    mem_fence(CLK_GLOBAL_MEM_FENCE);
    var_to_node[fp + out] = h_node;
    next_pc = ok;
  }
  else if (op == OP_PUT_NIL) {
    var_to_node[fp + out] = 0;
    next_pc = ok;
  }
  else if (op == OP_MAKE_LIST) {
    int h_node = alloc_heap(heap_alloc_ptr, max_heap);
    if (h_node < 0) {
      *status_flag = PC_ERROR_NO_HEAP;
      atomic_xchg(&ctx_state[i], STATE_FREE);
      return;
    }
    term_tag[h_node]   = TAG_STRUCT;
    term_val[h_node]   = FID_CONS;
    term_arity[h_node] = 2;
    term_arg0[h_node]  = var_to_node[fp + a0];
    term_arg1[h_node]  = var_to_node[fp + a1];
    mem_fence(CLK_GLOBAL_MEM_FENCE);
    var_to_node[fp + out] = h_node;
    next_pc = ok;
  }
  else if (op == OP_MAKE_STRUCT) {
    int h_node = alloc_heap(heap_alloc_ptr, max_heap);
    if (h_node < 0) {
      *status_flag = PC_ERROR_NO_HEAP;
      atomic_xchg(&ctx_state[i], STATE_FREE);
      return;
    }
    term_tag[h_node]   = TAG_STRUCT;
    term_val[h_node]   = a0;
    term_arity[h_node] = a1;
    term_arg0[h_node]  = -1;
    term_arg1[h_node]  = -1;
    term_arg2[h_node]  = -1;
    term_arg3[h_node]  = -1;
    mem_fence(CLK_GLOBAL_MEM_FENCE);
    var_to_node[fp + out] = h_node;
    next_pc = ok;
  }
  else if (op == OP_SET_ARG) {
    int h_node   = var_to_node[fp + a0];
    int val_node = var_to_node[fp + out];
    if (a1 == 0) term_arg0[h_node] = val_node;
    else if (a1 == 1) term_arg1[h_node] = val_node;
    else if (a1 == 2) term_arg2[h_node] = val_node;
    else if (a1 == 3) term_arg3[h_node] = val_node;
    mem_fence(CLK_GLOBAL_MEM_FENCE);
    next_pc = ok;
  }
  else if (op == OP_UNIFY) {
    int u = deref(var_to_node[fp + a0], term_tag, term_val, env_bind);
    int v = deref(var_to_node[fp + a1], term_tag, term_val, env_bind);
    if (u == v) {
      next_pc = ok;
    } else {
      int tu = term_tag[u];
      int tv = term_tag[v];
      if (tu == TAG_VAR || tv == TAG_VAR) {
        if (tu == TAG_VAR && tv == TAG_VAR && term_val[u] == term_val[v]) {
          next_pc = ok;
        } else {
          int var_node = (tu == TAG_VAR && (tv != TAG_VAR || term_val[u] > term_val[v])) ? u : v;
          int val_node = (var_node == u) ? v : u;
          int var_id   = term_val[var_node];
          int prev = atomic_cmpxchg(&env_bind[var_id], -1, val_node);
          if (prev == -1) {
            next_pc = ok;
          } else {
            atomic_or(active_flag, 1);
            return;
          }
        }
      } else if (tu == TAG_INT && tv == TAG_INT) {
        next_pc = (term_val[u] == term_val[v]) ? ok : fail;
      } else if (tu == TAG_STRUCT && tv == TAG_STRUCT &&
                 term_val[u] == term_val[v] && term_arity[u] == term_arity[v]) {
        int ar = term_arity[u];
        if (ar == 0) {
          next_pc = ok;
        } else {
          int args_u[4];
          args_u[0] = term_arg0[u]; args_u[1] = term_arg1[u];
          args_u[2] = term_arg2[u]; args_u[3] = term_arg3[u];
          int args_v[4];
          args_v[0] = term_arg0[v]; args_v[1] = term_arg1[v];
          args_v[2] = term_arg2[v]; args_v[3] = term_arg3[v];
          for (int k = 0; k < ar - 1; ++k) {
            int c_sub = alloc_ctx(free_ctx_pool, free_ctx_cur, free_ctx_cnt, ctx_alloc_ptr, max_ctx);
            int f_sub = alloc_frame(
                free_var_pool, free_var_cur, free_var_cnt, var_to_node, var_alloc_ptr,
                frame_mark, max_vars);
            if (c_sub < 0) {
              *status_flag = PC_ERROR_NO_CTX;
              atomic_xchg(&ctx_state[i], STATE_FREE);
              return;
            }
            if (f_sub < 0) {
              *status_flag = PC_ERROR_NO_VARS;
              atomic_xchg(&ctx_state[i], STATE_FREE);
              return;
            }
            atomic_xchg(&var_to_node[f_sub], args_u[k]);
            atomic_xchg(&var_to_node[f_sub + 1], args_v[k]);
            atomic_xchg(&ctx_pc[c_sub], 1);
            atomic_xchg(&ctx_fp[c_sub], f_sub);
            atomic_xchg(&ctx_tpl_base[c_sub], -1);
            atomic_xchg(&ctx_susp_flag[c_sub], 0);
            atomic_xchg(&ctx_state[c_sub], STATE_SPAWNED);
          }
          int f_last = alloc_frame(
              free_var_pool, free_var_cur, free_var_cnt, var_to_node, var_alloc_ptr,
              frame_mark, max_vars);
          if (f_last < 0) {
            *status_flag = PC_ERROR_NO_VARS;
            atomic_xchg(&ctx_state[i], STATE_FREE);
            return;
          }
          atomic_xchg(&var_to_node[f_last], args_u[ar - 1]);
          atomic_xchg(&var_to_node[f_last + 1], args_v[ar - 1]);
          atomic_xchg(&ctx_fp[i], f_last);
          atomic_or(active_flag, 1);
          return;
        }
      } else {
        next_pc = fail;
        DEBUG_FAIL;
      }
    }
  }
  else if (op == OP_ADD || op == OP_ADD_I ||
           op == OP_SUB || op == OP_SUB_I ||
           op == OP_MUL || op == OP_MUL_I ||
           op == OP_DIV || op == OP_DIV_I ||
           op == OP_MOD || op == OP_MOD_I) {
    const int u = deref(var_to_node[fp + a0],
                        term_tag, term_val, env_bind);
    int v_tag;
    int v_val;
    if (op == OP_ADD_I || op == OP_SUB_I || op == OP_MUL_I ||
        op == OP_DIV_I || op == OP_MOD_I) {
      v_tag = TAG_INT;
      v_val = a1;
    } else {
      const int v = deref(var_to_node[fp + a1],
                          term_tag, term_val, env_bind);
      v_tag = term_tag[v];
      v_val = term_val[v];
    }
    if (term_tag[u] == TAG_VAR || v_tag == TAG_VAR) {
      atomic_xchg(&ctx_state[i], STATE_SUSPEND);
      atomic_or(active_flag, 1);
      return;
    }
    if (term_tag[u] != TAG_INT || v_tag != TAG_INT) {
      next_pc = fail;
      DEBUG_FAIL;
    } else if ((op == OP_DIV || op == OP_DIV_I ||
                op == OP_MOD || op == OP_MOD_I) &&
               v_val == 0) {
      next_pc = fail;
      DEBUG_FAIL;
    } else {
      const int x = term_val[u];
      const int y = v_val;
      int res = 0;
      if (op == OP_ADD || op == OP_ADD_I) res = x + y;
      else if (op == OP_SUB || op == OP_SUB_I) res = x - y;
      else if (op == OP_MUL || op == OP_MUL_I) res = x * y;
      else if (op == OP_DIV || op == OP_DIV_I) res = x / y;
      else if (op == OP_MOD || op == OP_MOD_I) res = x % y;
      const int res_node = alloc_heap(heap_alloc_ptr, max_heap);
      if (res_node < 0) {
        *status_flag = PC_ERROR_NO_HEAP;
        atomic_xchg(&ctx_state[i], STATE_FREE);
        return;
      }
      term_tag[res_node]   = TAG_INT;
      term_val[res_node]   = res;
      term_arity[res_node] = 0;
      mem_fence(CLK_GLOBAL_MEM_FENCE);
      const int dst_node = deref(var_to_node[fp + out],
                                 term_tag, term_val, env_bind);
      if (term_tag[dst_node] == TAG_VAR) {
        const int var_id = term_val[dst_node];
        const int prev = atomic_cmpxchg(&env_bind[var_id], -1, res_node);
        if (prev == -1) {
          next_pc = ok;
        } else {
          const int bound_u = deref(prev, term_tag, term_val, env_bind);
          if (term_tag[bound_u] == TAG_INT && term_val[bound_u] == res) {
            next_pc = ok;
          } else {
            next_pc = fail;
            DEBUG_FAIL;
          }
        }
      } else if (term_tag[dst_node] == TAG_INT && term_val[dst_node] == res) {
        next_pc = ok;
      } else {
        next_pc = fail;
        DEBUG_FAIL;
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
      status_flag[4] = var_to_node[fp + a0];
      status_flag[5] = var_to_node[fp + a1];
      status_flag[6] = var_to_node[fp + out];
      status_flag[7] = fp;
    }
    *status_flag = PC_FAIL;
    atomic_xchg(&ctx_state[i], STATE_FREE);
  } else {
    atomic_xchg(&ctx_pc[i], next_pc);
    atomic_or(active_flag, 1);
  }
}
// =====================================================================
// Copy GC
// =====================================================================
inline int gc_forward_cell(
    const int old_index,
    const int init_heap_len,
    __global int* old_term_tag,
    __global int* old_term_val,
    __global int* old_term_arity,
    __global int* old_term_arg0,
    __global int* old_term_arg1,
    __global int* old_term_arg2,
    __global int* old_term_arg3,
    __global int* new_term_tag,
    __global int* new_term_val,
    __global int* new_term_arity,
    __global int* new_term_arg0,
    __global int* new_term_arg1,
    __global int* new_term_arg2,
    __global int* new_term_arg3,
    int* to_ptr,
    const int max_heap) {
  if (old_index < init_heap_len || old_index >= max_heap) {
    return old_index;
  }
  if (old_term_tag[old_index] == TAG_FORWARDED) {
    return old_term_val[old_index];
  }
  const int new_index = *to_ptr;
  ++(*to_ptr);

  new_term_tag[new_index]   = old_term_tag[old_index];
  new_term_val[new_index]   = old_term_val[old_index];
  new_term_arity[new_index] = old_term_arity[old_index];
  new_term_arg0[new_index]  = old_term_arg0[old_index];
  new_term_arg1[new_index]  = old_term_arg1[old_index];
  new_term_arg2[new_index]  = old_term_arg2[old_index];
  new_term_arg3[new_index]  = old_term_arg3[old_index];

  old_term_tag[old_index] = TAG_FORWARDED;
  old_term_val[old_index] = new_index;

  return new_index;
}

__kernel void copy_gc(
    const int init_heap_len,
    const int num_query_vars,
    __global int* query_var_nodes,
    const int ctx_used,
    __global const int* ctx_state,
    __global const int* ctx_fp,
    __global const int* ctx_nvars,
    __global int* var_to_node,
    __global int* frame_mark,
    __global int* env_bind,
    const int max_heap,
    __global int* old_term_tag,
    __global int* old_term_val,
    __global int* old_term_arity,
    __global int* old_term_arg0,
    __global int* old_term_arg1,
    __global int* old_term_arg2,
    __global int* old_term_arg3,
    __global int* new_term_tag,
    __global int* new_term_val,
    __global int* new_term_arity,
    __global int* new_term_arg0,
    __global int* new_term_arg1,
    __global int* new_term_arg2,
    __global int* new_term_arg3,
    __global int* heap_alloc_ptr) {
  if (get_global_id(0) != 0) {
    return;
  }
  volatile int to_ptr = init_heap_len;

  for (int q = 0; q < num_query_vars; ++q) {
    query_var_nodes[q] = gc_forward_cell(
        query_var_nodes[q], init_heap_len,
        old_term_tag, old_term_val, old_term_arity,
        old_term_arg0, old_term_arg1, old_term_arg2, old_term_arg3,
        new_term_tag, new_term_val, new_term_arity,
        new_term_arg0, new_term_arg1, new_term_arg2, new_term_arg3,
        &to_ptr, max_heap);
  }

  for (int c = 0; c < ctx_used; ++c) {
    if (atomic_add(&ctx_state[c], 0) != STATE_FREE) {
      const int fp = atomic_add(&ctx_fp[c], 0);
      if (fp >= 0) {
        const int f_idx = fp / FRAME_SIZE;
        // 同じ fp を共有する別コンテキスト（OP_SPAWN 直後など）で既に更新済みなら二重転送しない！
        if (frame_mark[f_idx] == 2) {
          continue;
        }
        frame_mark[f_idx] = 2;
        const int nvars = ctx_nvars[c];
        for (int r = 0; r < nvars; ++r) {
          var_to_node[fp + r] = gc_forward_cell(
              var_to_node[fp + r], init_heap_len,
              old_term_tag, old_term_val, old_term_arity,
              old_term_arg0, old_term_arg1, old_term_arg2, old_term_arg3,
              new_term_tag, new_term_val, new_term_arity,
              new_term_arg0, new_term_arg1, new_term_arg2, new_term_arg3,
              &to_ptr, max_heap);
        }
      }
    }
  }

  int scan_ptr = 0;
  while (scan_ptr < to_ptr) {
    const int tag = new_term_tag[scan_ptr];
    if (tag == TAG_VAR) {
      const int var_id = new_term_val[scan_ptr];
      if (var_id >= 0) {
        frame_mark[var_id / FRAME_SIZE] = 2;
        const int bound = env_bind[var_id];
        if (bound >= 0) {
          const int new_bound = gc_forward_cell(
              bound, init_heap_len,
              old_term_tag, old_term_val, old_term_arity,
              old_term_arg0, old_term_arg1, old_term_arg2, old_term_arg3,
              new_term_tag, new_term_val, new_term_arity,
              new_term_arg0, new_term_arg1, new_term_arg2, new_term_arg3,
              &to_ptr, max_heap);
          env_bind[var_id] = -new_bound - 2; // 0 --> -2, 1 --> -3
        }
      }
    } else if (tag == TAG_STRUCT) {
      const int ar = new_term_arity[scan_ptr];
      if (ar > 0)
        new_term_arg0[scan_ptr] = gc_forward_cell(
            new_term_arg0[scan_ptr], init_heap_len,
            old_term_tag, old_term_val, old_term_arity,
            old_term_arg0, old_term_arg1, old_term_arg2, old_term_arg3,
            new_term_tag, new_term_val, new_term_arity,
            new_term_arg0, new_term_arg1, new_term_arg2, new_term_arg3,
            &to_ptr, max_heap);
      if (ar > 1)
        new_term_arg1[scan_ptr] = gc_forward_cell(
            new_term_arg1[scan_ptr], init_heap_len,
            old_term_tag, old_term_val, old_term_arity,
            old_term_arg0, old_term_arg1, old_term_arg2, old_term_arg3,
            new_term_tag, new_term_val, new_term_arity,
            new_term_arg0, new_term_arg1, new_term_arg2, new_term_arg3,
            &to_ptr, max_heap);
      if (ar > 2)
        new_term_arg2[scan_ptr] = gc_forward_cell(
            new_term_arg2[scan_ptr], init_heap_len,
            old_term_tag, old_term_val, old_term_arity,
            old_term_arg0, old_term_arg1, old_term_arg2, old_term_arg3,
            new_term_tag, new_term_val, new_term_arity,
            new_term_arg0, new_term_arg1, new_term_arg2, new_term_arg3,
            &to_ptr, max_heap);
      if (ar > 3)
        new_term_arg3[scan_ptr] = gc_forward_cell(
            new_term_arg3[scan_ptr], init_heap_len,
            old_term_tag, old_term_val, old_term_arity,
            old_term_arg0, old_term_arg1, old_term_arg2, old_term_arg3,
            new_term_tag, new_term_val, new_term_arity,
            new_term_arg0, new_term_arg1, new_term_arg2, new_term_arg3,
            &to_ptr, max_heap);
    }
    ++scan_ptr;
  }

  *heap_alloc_ptr = to_ptr;
}

__kernel void gc_repack_pools(
    const int ctx_used,
    __global const int* restrict ctx_state,
    __global int*       restrict free_ctx_pool,
    __global int*       restrict free_ctx_cnt,
    const int init_frames,
    const int total_frames,
    __global int*       restrict frame_mark,
    __global int*       restrict env_bind,
    __global int*       restrict var_to_node,
    __global int*       restrict free_var_pool,
    __global int*       restrict free_var_cnt) {
  const int i = get_global_id(0);
  if (i < ctx_used) {
    if (atomic_add(&ctx_state[i], 0) == STATE_FREE) {
      const int pos = atomic_add(free_ctx_cnt, 1);
      free_ctx_pool[pos] = i;
    }
  }

  if (i < init_frames) {
    const int base = i * FRAME_SIZE;
    for (int k = 0; k < FRAME_SIZE; ++k) {
      const int b = env_bind[base + k];
      if (b <= -2) {
        env_bind[base + k] = -b - 2;  // -2 --> 0, -3 --> 1
      }
    }
  }

  if (i >= init_frames && i < total_frames) {
    const int base = i * FRAME_SIZE;
    const int m = frame_mark[i];
    if (m > 0) {
      frame_mark[i] = m - 1;
      for (int k = 0; k < FRAME_SIZE; ++k) {
        const int b = env_bind[base + k];
        if (b < -1) env_bind[base + k] = -b - 2;  // -2 --> 0, -3 --> 1
      }
    } else if (m == 0) {
      frame_mark[i] = -1;
      for (int k = 0; k < FRAME_SIZE; ++k) {
        env_bind[base + k] = -1;
      }
      const int pos = atomic_add(free_var_cnt, 1);
      free_var_pool[pos] = base;
    }
  }
}
