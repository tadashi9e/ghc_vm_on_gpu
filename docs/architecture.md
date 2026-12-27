# ghc_vm_on_gpu Architecture Reference

This document describes the internal virtual machine architecture, VRAM memory layout, 22-opcode CPS micro-instruction set, and the Zero-ABA parallel garbage collection mechanism used in **ghc_vm_on_gpu**.

---

## 1. Execution Model Overview

Traditional CPU implementations of Guarded Horn Clauses (GHC) rely on linked-list goal queues, dynamic heap-allocated stack frames, and pointer chasing. On GPU SIMT hardware, pointer chasing and fine-grained dynamic memory allocation cause severe memory divergence and lock contention.

**ghc_vm_on_gpu** solves this by transforming GIRL (`.gir`) code into **flat, fixed-width 3-Tuple CPS Micro-Instructions** operating over **1D `int32` Structure-of-Arrays (SoA)** buffers in VRAM.

* **1 GPU Thread = 1 Goal Context**: Every step dispatches `MAX_CTX` threads; each active thread executes a single micro-instruction (`O(1)`) and updates its continuation Program Counter (`ctx_pc`).
* **32-bit Index Addressing**: All object references are 32-bit signed integer array indices (`int32`) rather than 64-bit pointers, enabling coalesced global memory reads and halving memory footprint.

---

## 2. VRAM Memory Layout (Structure of Arrays)

All runtime data structures reside in GPU global memory across four independent flat array groups:

```text
==============================================================================
  VRAM (GPU Global Memory) : Flat 1D int32 Arrays (SoA)
==============================================================================

[ 1. Context Pool (MAX_CTX slots) ]  <-- Indexed by GPU thread ID `i`
  ctx_state[i]    : STATE_FREE(0) | STATE_READY(1) | STATE_SUSPEND(2) | STATE_SPAWNED(3)
  ctx_pc[i]       : Current micro-instruction index (Program Counter)
  ctx_fp[i]       : Base index in `var_to_node` (Frame Pointer, 24-word aligned)
  ctx_susp_flag[i]: Non-zero if any guard encountered an unbound variable
  ctx_tpl_base[i] : Offset in `arg_tpl_pool` passed to `OP_ENTER` (-1 if none)

[ 2. Micro-Instruction Table (Read-Only) ]
  PC=0 : System dummy exit (`OP_PUT_NIL -> PC_DONE`)
  PC=1 : System shared recursive unification subroutine (`OP_UNIFY(0, 1) -> PC_DONE`)
  PC>=2: Compiled user predicates
  Arrays: `inst_op`, `inst_a0`, `inst_a1`, `inst_out`, `inst_ok`, `inst_fail`
  `arg_tpl_pool`: Flat integer array storing register indices for `OP_SPAWN`/`OP_JUMP`

[ 3. Variable Environment & Fixed Frames (MAX_VARS slots) ]
  var_to_node[fp + reg] : Maps local register `reg` (0..23) to a Term Heap index
  env_bind[var_id]      : Global single-assignment table (-1 = unbound, >=0 = Heap index)
  * Note: `env_bind` is streamed to the host to render the real-time binding map.

[ 4. Term Heap (MAX_HEAP cells) ]
  Index #0 : System reserved empty list `[]` (`TAG_STRUCT`, `val=10`, `arity=0`)
  term_tag[n]   : TAG_VAR(0) | TAG_INT(1) | TAG_STRUCT(2)
  term_val[n]   : var_id (if VAR) | immediate int (if INT) | functor_id (if STRUCT)
  term_arity[n] : 0 (if VAR/INT) | 0..4 (if STRUCT)
  term_arg0..3[n]: Child heap indices for structures and list cells (`[H|T]`)
==============================================================================
```

### Reserved Constants

| Constant | Value | Meaning |
| :--- | :---: | :--- |
| `PC_DONE` | `-1` | Normal termination of a goal context |
| `PC_FAIL` | `-2` | Failure continuation (or global VM failure if unrecovered) |
| `FID_NIL` | `10` | Functor ID for empty list `[]` (always allocated at Heap `#0`) |
| `FID_CONS` | `11` | Functor ID for list cons cell `[H|T]` (`arity = 2`) |
| `FRAME_SIZE` | `24` | Fixed register frame size per predicate activation |

---

## 3. Micro-Instruction Set Specification (22 Opcodes)

Every instruction is encoded as a 6-tuple: `(op, a0, a1, out, ok, fail)`.
Upon execution, a thread transitions to `ok` on success, `fail` on guard mismatch, `PC_DONE` upon completion, or suspends (`STATE_SUSPEND`) when waiting on an unbound variable.

### A. Control & Frame Management (`1 .. 4`)

| Opcode | Name | Operands | Semantics |
| :---: | :--- | :--- | :--- |
| `1` | `OP_ENTER` | `a0`: `num_vars`<br>`a1`: `arity` | Allocates a 24-word local frame, copies `arity` arguments directly from parent frame using `ctx_tpl_base`, and initializes `num_vars - arity` fresh `TAG_VAR` cells. |
| `2` | `OP_SPAWN` | `a0`: `target_pc`<br>`a1`: `arity`<br>`out`: `tpl_base` | Allocates a new context slot in `STATE_SPAWNED`, passing parent `fp` and `tpl_base` without allocating an intermediate frame. |
| `3` | `OP_JUMP` | `a0`: `target_pc`<br>`a1`: `arity`<br>`out`: `tpl_base` | Tail-call optimization: reuses current context `i` and jumps directly to `target_pc` with `tpl_base`. |
| `4` | `OP_SUSPEND` | `a0`: `retry_pc`<br>`ok`: `next_pc` | If `ctx_susp_flag != 0`, resets flag, sets `pc = retry_pc`, and enters `STATE_SUSPEND`. Otherwise jumps to `ok` (e.g., `otherwise` clause) or fails (`PC_FAIL`). |

### B. Guard Matching & Inspection (`5 .. 8`, `19 .. 20`)
*Note: Guard instructions never mutate `env_bind`. If an inspected term is `TAG_VAR`, they set `ctx_susp_flag = 1` and branch to `fail`.*

| Opcode | Name | Operands | Semantics |
| :---: | :--- | :--- | :--- |
| `5` | `OP_MATCH_INT` | `a0`: `reg`<br>`a1`: `imm_int` | Succeeds (`ok`) if `deref(reg)` is `TAG_INT` equal to `imm_int`. |
| `6` | `OP_MATCH_NIL` | `a0`: `reg` | Succeeds (`ok`) if `deref(reg)` is `FID_NIL` (`[]`). |
| `7` | `OP_MATCH_LIST` | `a0`: `reg`<br>`a1`: `head_reg`<br>`out`: `tail_reg` | Succeeds (`ok`) if `deref(reg)` is `FID_CONS`, binding `arg0` to `head_reg` and `arg1` to `tail_reg` (`-1` = void). |
| `8` | `OP_CMP` | `a0`: `reg0`<br>`a1`: `reg1`<br>`out`: `cmp_op` | Integer comparison (`0:<`, `1:<=`, `2:>`, `3:>=`, `4:==`, `5:!=`). Suspends if either operand is `TAG_VAR`. |
| `19` | `OP_MATCH_STRUCT` | `a0`: `reg`<br>`a1`: `fid`<br>`out`: `arity` | Succeeds (`ok`) if `deref(reg)` is `TAG_STRUCT` matching `fid` and `arity`. |
| `20` | `OP_GET_ARG` | `a0`: `struct_reg`<br>`a1`: `arg_idx`<br>`out`: `dst_reg` | Extracts child `arg_idx` (`0..3`) of `deref(struct_reg)` into local register `dst_reg`. |

### C. Term Construction & Unification (`9 .. 12`, `21 .. 22`)

| Opcode | Name | Operands | Semantics |
| :---: | :--- | :--- | :--- |
| `9` | `OP_PUT_INT` | `a0`: `imm_int`<br>`out`: `dst_reg` | Allocates a `TAG_INT` cell with value `imm_int` and stores it in `dst_reg`. |
| `10` | `OP_PUT_NIL` | `out`: `dst_reg` | Stores system reserved Node `#0` (`[]`) into `dst_reg`. |
| `11` | `OP_MAKE_LIST` | `a0`: `head_reg`<br>`a1`: `tail_reg`<br>`out`: `dst_reg` | Allocates a `FID_CONS` (`[H|T]`) cell pointing to `head_reg` and `tail_reg`. |
| `12` | `OP_UNIFY` | `a0`: `reg0`<br>`a1`: `reg1` | Atomic single-assignment unification via `atomic_cmpxchg(&env_bind[var_id], -1, val)`. For matching structures (`arity >= 2`), spawns parallel sub-unification contexts using `PC=1`. |
| `21` | `OP_MAKE_STRUCT` | `a0`: `fid`<br>`a1`: `arity`<br>`out`: `dst_reg` | Allocates an empty `TAG_STRUCT` header with `fid` and `arity`. |
| `22` | `OP_SET_ARG` | `a0`: `struct_reg`<br>`a1`: `arg_idx`<br>`out`: `val_reg` | Sets child slot `arg_idx` (`0..3`) of `struct_reg` to `val_reg`. |

### D. Arithmetic ALU (`13 .. 15`, `17 .. 18`)
*Note: Arithmetic instructions execute in the body (or post-guard suspension check). If either input is `TAG_VAR`, the thread immediately enters `STATE_SUSPEND` and retries on the next step.*

| Opcode | Name | Operands | Semantics |
| :---: | :--- | :--- | :--- |
| `13` | `OP_ADD` | `a0`, `a1`, `out` | `out = a0 + a1` (unifies result integer with `out`) |
| `14` | `OP_SUB` | `a0`, `a1`, `out` | `out = a0 - a1` |
| `15` | `OP_MUL` | `a0`, `a1`, `out` | `out = a0 * a1` |
| `17` | `OP_DIV` | `a0`, `a1`, `out` | `out = a0 / a1` (fails on division by zero) |
| `18` | `OP_MOD` | `a0`, `a1`, `out` | `out = a0 % a1` (fails on modulo by zero) |

---

## 4. Zero-ABA GPU-Resident Parallel Garbage Collector

### Eliminating ABA Deadlocks & PCIe Bottlenecks
Lock-free linked free-lists using `atomic_cmpxchg` suffer from the classic **ABA problem** under massive GPU thread contention, causing self-loops and kernel hangs. Conversely, reading back tens of millions of mark flags to the host CPU for compaction incurs ~150–250 ms PCIe transfer stalls.

**ghc_vm_on_gpu** solves both issues with a **GPU-Resident Atomic Compaction** design:

1. **Lock-Free Array Pool Allocation (During VM Execution)**
   * Contexts (`ctx`), heap cells (`heap`), and 24-word register frames (`var`) each maintain a flat array of free indices (`free_*_pool`) and an atomic cursor (`free_*_cur`).
   * Threads execute `idx = atomic_add(free_*_cur, 1)` to claim recycled slots in `O(1)` time without any `while` loops, falling back to bump-pointer allocation (`*_alloc_ptr`) once a pool is exhausted.

2. **Working-Set Cap Triggering**
   * Every 5 steps, the host checks allocation pointers against bounded working-set thresholds (e.g., `262K` contexts, `2.09M` heap cells, `4.19M` variable slots). Triggering GC at compact working-set caps keeps scan ranges small and prevents memory bloat.

3. **Three-Phase GPU-Resident Collection**
   * **Phase 1 — `gc_mark_roots`**: Marks query result variables and all 24-word frames belonging to active (`ctx_state != STATE_FREE`) contexts.
   * **Phase 2 — Multi-Hop `gc_mark_propagate` (with 8x Batch Dispatch)**:
     * Each thread walks up to **32 consecutive hops** along list tails (`term_arg1`) and variable chains (`TAG_VAR -> env_bind`) within a single kernel invocation, using `atomic_xchg(&heap_mark[cur], 2)` to avoid duplicate work.
     * The host enqueues **8 propagation passes asynchronously** before reading back the 4-byte `changed_flag`, cutting CPU-GPU synchronization stalls by 8x.
   * **Phase 3 — `gc_sweep_and_pack`**:
     * A single parallel pass scans active ranges and writes unclaimed indices directly into `free_ctx_pool`, `free_heap_pool`, and `free_var_pool` via `atomic_add(free_*_cnt, 1)`, while clearing mark bits and resetting unreachable `env_bind` entries to `-1`.
     * Only **12 bytes** (three 32-bit pool counters) are read back to the host.
