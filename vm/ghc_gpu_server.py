#! /bin/env python3
# -*- mode: python -*-
import argparse
import json
import logging
import os
import socket
import struct
import time
import numpy as np
import pyopencl as cl
import pygame
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(filename)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("ghc_gpu_server")

# Maximum VRAM Resources
MAX_CTX  = 2097152    # 2M
MAX_HEAP = 8388608    # 8M
#MAX_VARS = 33554432   # 32M
#MAX_VARS = 67108864
MAX_VARS = 134217728

# GC_HEAP_LIMIT = 100
GC_HEAP_LIMIT = MAX_HEAP // 4
GC_HARD_LIMIT = int(MAX_HEAP * 0.85)

FRAME_SIZE = 24

STATE_FREE    = 0
STATE_READY   = 1
STATE_SUSPEND = 2
STATE_SPAWNED = 3

PC_DONE = -1
PC_FAIL = -2
PC_ERROR_NO_CTX = -10
PC_ERROR_NO_VARS = -11
PC_ERROR_NO_HEAP = -12


WIDTH  = 1024
HEIGHT = 512

TAG_MASK      = 0x7
TAG_SHIFT     = 3

TAG_REF       = 0
TAG_INT       = 1
TAG_ATOM      = 2
TAG_LIST      = 3
TAG_STRUCT    = 4
TAG_UNBOUND   = 5
TAG_FORWARDED = 7

FID_NIL       = 0
FID_CONS      = 11

# ----------------------------------------------------------------------

def to_i32(raw: int) -> int:
    return int(np.uint32(raw & 0xFFFFFFFF).view(np.int32))

def make_ref(ptr: int) -> int:
    return to_i32(((ptr & 0x1FFFFFFF) << TAG_SHIFT) | TAG_REF)

def make_unbound(ptr: int) -> int:
    return to_i32(((ptr & 0x1FFFFFFF) << TAG_SHIFT) | TAG_UNBOUND)

INT29_MIN = -(1 << 28)       # -268435456
INT29_MAX = (1 << 28) - 1    #  268435455

def make_int(val: int) -> int:
    if val < INT29_MIN or val > INT29_MAX:
        raise ValueError(f"Integer {val} out of 29-bit signed range [{INT29_MIN}, {INT29_MAX}]")
    return to_i32(((val & 0x1FFFFFFF) << TAG_SHIFT) | TAG_INT)

def make_atom(atom_id: int) -> int:
    return to_i32(((atom_id & 0x1FFFFFFF) << TAG_SHIFT) | TAG_ATOM)

def make_list(ptr: int) -> int:
    return to_i32(((ptr & 0x1FFFFFFF) << TAG_SHIFT) | TAG_LIST)

def make_struct(ptr: int) -> int:
    return to_i32(((ptr & 0x1FFFFFFF) << TAG_SHIFT) | TAG_STRUCT)

def make_struct_header(fid: int, arity: int) -> int:
    return to_i32(((arity & 0xFF) << 24) | ((fid & 0x1FFFFF) << 3) | TAG_HDR)

def get_tag(word: int) -> int:
    return int(word) & TAG_MASK

def get_val(word: int) -> int:
    return int(np.int32(word)) >> TAG_SHIFT

def build_tagged_init_state(payload):
    old_tag = payload["tag"]
    old_val = payload["val"]
    old_ari = payload["arity"]
    old_a0  = payload["arg0"]
    old_a1  = payload["arg1"]
    old_a2  = payload.get("arg2", [-1] * len(old_tag))
    old_a3  = payload.get("arg3", [-1] * len(old_tag))
    n_old   = len(old_tag)

    heap_words     = []
    node_to_word   = [0] * n_old
    visited        = [False] * n_old
    var_id_to_word = {}  # 旧 var_id -> 共通の tagged REF ワード

    def convert_node(idx: int) -> int:
        if idx < 0 or idx >= n_old:
            return make_atom(FID_NIL)
        if visited[idx]:
            return node_to_word[idx]
        visited[idx] = True

        t  = old_tag[idx]
        v  = old_val[idx]
        ar = old_ari[idx]

        if t == 0:
            # 同じ旧 var_id を持つノードは同一のヒープセル・REF ワードを共有する
            if v in var_id_to_word:
                w = var_id_to_word[v]
            else:
                ptr = len(heap_words)
                heap_words.append(make_unbound(ptr))
                w = make_ref(ptr)
                var_id_to_word[v] = w
            node_to_word[idx] = w
            return w
        elif t == 1:
            w = make_int(v)
        elif t == 2:
            if v == FID_NIL and ar == 0:
                w = make_atom(FID_NIL)
            elif v == FID_CONS and ar == 2:
                ptr = len(heap_words)
                heap_words.extend([0, 0])
                w = make_list(ptr)
                node_to_word[idx] = w
                heap_words[ptr]     = convert_node(old_a0[idx])
                heap_words[ptr + 1] = convert_node(old_a1[idx])
                return w
            elif ar == 0:
                w = make_atom(v)
            else:
                ptr = len(heap_words)
                heap_words.extend([0] * (1 + ar))
                w = make_struct(ptr)
                node_to_word[idx] = w
                heap_words[ptr] = make_struct_header(v, ar)
                old_args = [old_a0[idx], old_a1[idx], old_a2[idx], old_a3[idx]]
                for k in range(ar):
                    heap_words[ptr + 1 + k] = convert_node(old_args[k])
                return w
        else:
            w = make_atom(FID_NIL)

        node_to_word[idx] = w
        return w

    for i in range(n_old):
        convert_node(i)

    if len(heap_words) == 0:
        heap_words.append(make_atom(FID_NIL))

    init_heap_arr     = np.array(heap_words, dtype=np.int32)
    tagged_call_args  = [node_to_word[h] for h in payload["init_call_args"]]
    tagged_query_vars = [node_to_word[h] for h in payload["query_var_nodes"]]

    raw_tpl    = payload.get("arg_tpl_pool", [])
    new_tpl    = []
    const_pool = []
    for spec in raw_tpl:
        if spec >= 0:
            new_tpl.append(spec)
        else:
            old_h = -spec - 1
            w = node_to_word[old_h] if 0 <= old_h < n_old else make_atom(FID_NIL)
            c_idx = len(const_pool)
            const_pool.append(w)
            new_tpl.append(-c_idx - 1)

    tpl_arr   = np.array(new_tpl if len(new_tpl) > 0 else [], dtype=np.int32)
    const_arr = np.array(const_pool if len(const_pool) > 0 else [], dtype=np.int32)
    return init_heap_arr, tagged_call_args, tagged_query_vars, tpl_arr, const_arr

def pad_inst(arr):
    if len(arr) < 4096:  # page size padding
        return np.pad(arr, (0, 4096 - len(arr)), constant_values=-2)
    return arr

def create_heap_space(
        ctx, queue, max_heap,
        init_tag=None, init_val=None, init_arity=None,
        init_a0=None, init_a1=None, init_a2=None, init_a3=None):
    mf = cl.mem_flags
    byte_size = max_heap * 4  # int32 = 4 bytes
    heap = {
        "tag":   cl.Buffer(ctx, mf.READ_WRITE, size=byte_size),
        "val":   cl.Buffer(ctx, mf.READ_WRITE, size=byte_size),
        "arity": cl.Buffer(ctx, mf.READ_WRITE, size=byte_size),
        "arg0":  cl.Buffer(ctx, mf.READ_WRITE, size=byte_size),
        "arg1":  cl.Buffer(ctx, mf.READ_WRITE, size=byte_size),
        "arg2":  cl.Buffer(ctx, mf.READ_WRITE, size=byte_size),
        "arg3":  cl.Buffer(ctx, mf.READ_WRITE, size=byte_size),
    }
    if init_tag is not None:
        cl.enqueue_copy(queue, heap["tag"],
                        np.pad(init_tag,   (0, max_heap - len(init_tag)))).wait()
    if init_val is not None:
        cl.enqueue_copy(queue, heap["val"],
                        np.pad(init_val,   (0, max_heap - len(init_val)))).wait()
    if init_arity is not None:
        cl.enqueue_copy(queue, heap["arity"],
                        np.pad(init_arity, (0, max_heap - len(init_arity)),
                               constant_values=0)).wait()
    if init_a0 is not None:
        cl.enqueue_copy(queue, heap["arg0"],
                        np.pad(init_a0, (0, max_heap - len(init_a0)),
                               constant_values=-1)).wait()
    if init_a1 is not None:
        cl.enqueue_copy(queue, heap["arg1"],
                        np.pad(init_a1, (0, max_heap - len(init_a1)),
                               constant_values=-1)).wait()
    if init_a2 is not None:
        cl.enqueue_copy(queue, heap["arg2"],
                        np.pad(init_a2, (0, max_heap - len(init_a2)),
                               constant_values=-1)).wait()
    if init_a3 is not None:
        cl.enqueue_copy(queue, heap["arg3"],
                        np.pad(init_a3, (0, max_heap - len(init_a3)),
                               constant_values=-1)).wait()
    return heap

class GhcGpuServer:
    def __init__(self, host="127.0.0.1", port=9999, kernel_path=None, has_gui=False, gif_path=None):
        self.gif_frames = []
        self.gif_path = gif_path
        self.host = host
        self.port = port
        self.running = True
        self.has_gui = has_gui

        if kernel_path is None:
            kernel_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vm_kernel.cl")

        platforms = cl.get_platforms()
        devices = platforms[0].get_devices(device_type=cl.device_type.GPU)
        if not devices:
            devices = platforms[0].get_devices()
        self.device = devices[0]
        logger.info(f"[GHC GPU VM] Using OpenCL device: {self.device.name}")

        self.ctx = cl.Context([self.device])
        self.queue = cl.CommandQueue(self.ctx)

        with open(kernel_path, "r", encoding="utf-8") as f:
            kernel_src = f.read()
        self.prg = cl.Program(self.ctx, kernel_src).build()

        self.knl_micro         = cl.Kernel(self.prg, "vm_step_micro")
        self.knl_gc_roots      = cl.Kernel(self.prg, "gc_copy_roots")
        self.knl_gc_wave       = cl.Kernel(self.prg, "gc_scan_wave")
        self.knl_repack_ctx    = cl.Kernel(self.prg, "gc_repack_contexts")
        if self.has_gui:
            pygame.init()
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("GHC VM on GPU (OpenCL + Copying GC)")
            self.clock = pygame.time.Clock()

        self.hist_ready   = np.zeros(WIDTH, dtype=np.int32)
        self.hist_suspend = np.zeros(WIDTH, dtype=np.int32)

    def render_dashboard(self, ctx_arr, heap_arr, heap_used, step, elapsed_ms,
                         gc_count):
        if not self.has_gui or not self.running:
            return

        panel_w, panel_h = 512, 384
        graph_h = panel_h
        sub_w, sub_h = panel_w // 2, panel_h // 2  # 256 x 192 = 49,152 cells
        n_cells = sub_w * sub_h
        canvas = np.zeros((panel_h * 2, panel_w * 2, 3), dtype=np.uint8)

        # -----------------------------------------------------------------
        # 1. Top-Left Panel: Context States (256 x 192 = 49,152 contexts)
        # -----------------------------------------------------------------
        c_slice = ctx_arr[:n_cells].reshape((sub_h, sub_w))
        ctx_rgb = np.zeros((sub_h, sub_w, 3), dtype=np.uint8)
        ctx_rgb[c_slice == STATE_FREE]    = [14, 18, 28]     # Dark navy
        ctx_rgb[c_slice == STATE_READY]   = [40, 220, 110]   # Emerald green
        ctx_rgb[c_slice == STATE_SUSPEND] = [245, 165, 35]   # Amber
        ctx_rgb[c_slice == STATE_SPAWNED] = [70, 210, 255]   # Cyan
        canvas[:panel_h, :panel_w] = np.repeat(np.repeat(ctx_rgb, 2, axis=0), 2, axis=1)

        # -----------------------------------------------------------------
        # 2. Top-Right Panel: Unified Heap (Semantic Palette + Heatmap + Scanline)
        # -----------------------------------------------------------------
        stride = max(1, (MAX_HEAP // n_cells) + 1)
        sampled = heap_arr[::stride][:n_cells]
        if len(sampled) < n_cells:
            sampled = np.pad(sampled, (0, n_cells - len(sampled)), constant_values=make_atom(FID_NIL))

        tags = sampled & 0x7
        vals = (sampled >> 3) & 0xFF

        # 3-bit Tag -> RGB
        palette = np.array([
            [ 45, 120, 220],  # 0: TAG_REF
            [ 40, 210, 120],  # 1: TAG_INT
            [ 60, 225, 180],  # 2: TAG_ATOM
            [245, 185,  45],  # 3: TAG_LIST
            [225,  75, 195],  # 4: TAG_STRUCT
            [ 80, 240, 255],  # 5: TAG_UNBOUND
            [140,  50, 180],  # 6: TAG_HDR
            [255,  60,  60],  # 7: TAG_FORWARDED
        ], dtype=np.int16)
        base_col = palette[tags]
        shade = (vals[:, None].astype(np.int16) - 128) >> 3
        col = np.clip(base_col + shade, 0, 255)

        # bright changing cells
        if getattr(self, "prev_heap_sampled", None) is not None and self.prev_heap_stride == stride:
            changed = (sampled != self.prev_heap_sampled)
            col[changed] = np.clip(col[changed] + 75, 0, 255)
        self.prev_heap_sampled = sampled.copy()
        self.prev_heap_stride = stride

        # mask unused region
        scaled_used = min(n_cells, heap_used // stride)
        used_mask = (np.arange(n_cells) < scaled_used)
        col[~used_mask] = [14, 18, 28]

        # white dot is current heap_alloc_ptr
        if 0 <= scaled_used < n_cells:
            cursor_row = scaled_used // sub_w
            row_start = cursor_row * sub_w
            col[row_start : row_start + sub_w] = [240, 245, 255]

        heap_rgb = col.reshape((sub_h, sub_w, 3)).astype(np.uint8)
        canvas[:panel_h, panel_w:] = np.repeat(np.repeat(heap_rgb, 2, axis=0), 2, axis=1)

        # -----------------------------------------------------------------
        # 3. Bottom Panel: Time-series Graph & Telemetry Overlay
        # -----------------------------------------------------------------
        n_ready   = int(np.count_nonzero((ctx_arr == STATE_READY) |
                                         (ctx_arr == STATE_SPAWNED)))
        n_suspend = int(np.count_nonzero(ctx_arr == STATE_SUSPEND))

        self.hist_ready[:-1]   = self.hist_ready[1:]
        self.hist_suspend[:-1] = self.hist_suspend[1:]
        self.hist_ready[-1]    = n_ready
        self.hist_suspend[-1]  = n_suspend
        max_val = max(int(np.max(self.hist_ready + self.hist_suspend)), 16)
        y_coords = np.arange(graph_h)[::-1, None]
        h_r = ((self.hist_ready / max_val) * (graph_h - 8)).astype(np.int32)[None, :]
        h_s = (((self.hist_ready + self.hist_suspend) / max_val) * (graph_h - 8)).astype(np.int32)[None, :]
        graph_area = canvas[panel_h:, :]
        graph_area[y_coords < h_s] = [220, 110, 20]
        graph_area[y_coords < h_r] = [40, 220, 110]

        surf = pygame.surfarray.make_surface(canvas.swapaxes(0, 1))
        self.screen.blit(surf, (0, 0))
        pygame.display.set_caption(
            f"GHC VM on GPU | Step: {step:6d} | Ready: {n_ready:6d} | Susp: {n_suspend:6d} | GC: {gc_count:4d} | {elapsed_ms:.1f}ms"
        )
        if self.gif_path:
            self.gif_frames.append(Image.fromarray(canvas))
        pygame.display.flip()

    def deref_host(self, node, tag_arr, val_arr, bind_arr):
        steps = 0
        while 0 <= node < len(tag_arr) and tag_arr[node] == 0 and steps < 4096:
            vid = val_arr[node]
            if vid < 0 or vid >= len(bind_arr):
                break
            nxt = bind_arr[vid]
            if nxt == -1 or nxt == node:
                break
            node = nxt
            steps += 1
        return node

    def extract_term(self, node, tag_arr, val_arr, ari_arr, a0_arr, a1_arr, a2_arr, a3_arr, bind_arr, depth=0):
        if depth > 256:
            return {"type": "ellipsis"}
        node = self.deref_host(node, tag_arr, val_arr, bind_arr)
        if node < 0 or node >= len(tag_arr):
            return {"type": "invalid", "node": int(node)}

        tag = int(tag_arr[node])
        val = int(val_arr[node])
        if tag == 0:
            return {"type": "var", "id": val}
        elif tag == 1:
            return {"type": "int", "val": val}
        elif tag == 2:
            if val == 10:
                return []
            elif val == 11:
                elems = []
                cur = node
                while True:
                    cur = self.deref_host(cur, tag_arr, val_arr, bind_arr)
                    if tag_arr[cur] == 2 and val_arr[cur] == 11:
                        h_val = self.extract_term(
                            a0_arr[cur], tag_arr, val_arr, ari_arr, a0_arr, a1_arr, a2_arr, a3_arr, bind_arr, depth + 1
                        )
                        elems.append(h_val)
                        cur = a1_arr[cur]
                    elif tag_arr[cur] == 2 and val_arr[cur] == 10:
                        return elems
                    else:
                        tail_val = self.extract_term(
                            cur, tag_arr, val_arr, ari_arr, a0_arr, a1_arr, a2_arr, a3_arr, bind_arr, depth + 1
                        )
                        return {"type": "improper_list", "head": elems, "tail": tail_val}
            else:
                ar = int(ari_arr[node])
                arg_arrays = [a0_arr, a1_arr, a2_arr, a3_arr]
                args = [
                    self.extract_term(arg_arrays[k][node], tag_arr, val_arr, ari_arr, a0_arr, a1_arr, a2_arr, a3_arr, bind_arr, depth + 1)
                    for k in range(min(ar, 4))
                ]
                return {"type": "struct", "functor_id": val, "args": args}
        return {"type": "unknown", "tag": tag}

    def run_gc(self, bufs, b_heap_active, b_heap_backup, ctx_used, heap_used, num_query_vars):
        t_gc0 = time.perf_counter()

        zero_buf = np.zeros(1, dtype=np.int32)
        cl.enqueue_copy(self.queue, bufs["heap_alloc_ptr"], zero_buf)

        # 1. Parallel Root Forwarding (all active contexts simultaneously)
        grid_roots = max(ctx_used, 1)
        self.knl_gc_roots(
            self.queue, (grid_roots,), None,
            np.int32(num_query_vars), bufs["qvar_words"],
            np.int32(ctx_used), bufs["ctx_state"], bufs["reg_file"],
            b_heap_active, b_heap_backup, bufs["obj_marks"],
            bufs["heap_alloc_ptr"], np.int32(MAX_HEAP)
        )

        # 2. Parallel BFS Wavefront Loop until no new objects are copied
        scan_begin = 0
        ptr_host = np.zeros(1, dtype=np.int32)
        waves = 0
        while True:
            cl.enqueue_copy(self.queue, ptr_host, bufs["heap_alloc_ptr"]).wait()
            scan_end = int(ptr_host.item(0))
            if scan_begin >= scan_end:
                break
            wave_size = scan_end - scan_begin
            self.knl_gc_wave(
                self.queue, (wave_size,), None,
                np.int32(scan_begin), np.int32(scan_end),
                b_heap_active, b_heap_backup, bufs["obj_marks"],
                bufs["heap_alloc_ptr"], np.int32(MAX_HEAP)
            )
            scan_begin = scan_end
            waves += 1

        # Ensure surviving heap pointer is at least 1
        surviving = max(1, scan_begin)
        if scan_begin == 0:
            cl.enqueue_copy(self.queue, bufs["heap_alloc_ptr"], np.array([1], dtype=np.int32))

        # 3. Reclaim Freed Contexts in parallel
        cl.enqueue_copy(self.queue, bufs["free_ctx_cur"], zero_buf)
        cl.enqueue_copy(self.queue, bufs["free_ctx_cnt"], zero_buf)
        self.knl_repack_ctx(
            self.queue, (grid_roots,), None,
            np.int32(ctx_used), bufs["ctx_state"],
            bufs["free_ctx_pool"], bufs["free_ctx_cnt"]
        )

        out_ctx_cnt = np.zeros(1, dtype=np.int32)
        cl.enqueue_copy(self.queue, out_ctx_cnt, bufs["free_ctx_cnt"]).wait()

        reclaimed = max(0, heap_used - surviving)
        pct = (reclaimed / heap_used * 100.0) if heap_used > 0 else 0.0
        gc_ms = (time.perf_counter() - t_gc0) * 1000.0
        logger.info(
            f"[GPU-GC] {gc_ms:.2f}ms (waves={waves}) | heap: {heap_used} -> {surviving} "
            f"(reclaimed: {reclaimed}, {pct:.1f}%) | recycled ctx={out_ctx_cnt.item(0)}"
        )
        return int(out_ctx_cnt.item(0)), surviving

    def deref_word(self, word: int, res_heap: np.ndarray) -> int:
        steps = 0
        while get_tag(word) == TAG_REF and steps < 65536:
            ptr = get_val(word)
            if ptr < 0 or ptr >= len(res_heap):
                break
            nxt = int(res_heap[ptr])
            if get_tag(nxt) == TAG_UNBOUND or nxt == word:
                break
            word = nxt
            steps += 1
        return word

    def extract_term(self, word: int, res_heap: np.ndarray, depth: int = 0):
        if depth > 200:
            return "..."
        w = self.deref_word(word, res_heap)
        tag = get_tag(w)
        val = get_val(w)

        if tag in (TAG_REF, TAG_UNBOUND):
            return {"type": "var", "id": val}
        elif tag == TAG_INT:
            return val
        elif tag == TAG_ATOM:
            if val == FID_NIL:
                return []
            return {"type": "atom", "id": val}
        elif tag == TAG_LIST:
            if val < 0 or val + 1 >= len(res_heap):
                return {"type": "invalid_list", "ptr": val}
            head = self.extract_term(int(res_heap[val]),     res_heap, depth + 1)
            tail = self.extract_term(int(res_heap[val + 1]), res_heap, depth + 1)
            if isinstance(tail, list):
                return [head] + tail
            return {"head": head, "tail": tail}
        elif tag == TAG_STRUCT:
            if val < 0 or val >= len(res_heap):
                return {"type": "invalid_struct", "ptr": val}
            hdr   = int(np.uint32(res_heap[val]))
            arity = (hdr >> 24) & 0xFF
            fid   = (hdr >> 3) & 0x1FFFFF
            args  = [
                self.extract_term(int(res_heap[val + 1 + k]), res_heap, depth + 1)
                for k in range(arity)
            ]
            return {"functor": fid, "args": args}
        return None

    def execute_program(self, payload):
        current_gc_limit = GC_HEAP_LIMIT
        ctx_limit = int(MAX_CTX * 0.65)
        mf = cl.mem_flags

        inst_op   = np.array(payload["inst_op"],   dtype=np.int32)
        inst_a0   = np.array(payload["inst_a0"],   dtype=np.int32)
        inst_a1   = np.array(payload["inst_a1"],   dtype=np.int32)
        inst_out  = np.array(payload["inst_out"],  dtype=np.int32)
        inst_ok   = np.array(payload["inst_ok"],   dtype=np.int32)
        inst_fail = np.array(payload["inst_fail"], dtype=np.int32)

        init_heap_arr, tagged_call_args, tagged_query_vars, tpl_pool, const_pool = \
            build_tagged_init_state(payload)
        init_heap_len = len(init_heap_arr)

        query_entry_pc  = int(payload["query_entry_pc"])
        num_query_vars  = int(payload["num_query_vars"])
        query_var_names = payload["query_var_names"]
        steps_per_frame = int(payload.get("steps_per_frame", 10)) if self.has_gui else 0

        # (A) Context arrays & pool
        ctx_state     = np.zeros(MAX_CTX, dtype=np.int32)
        ctx_pc        = np.zeros(MAX_CTX, dtype=np.int32)
        ctx_susp_flag = np.zeros(MAX_CTX, dtype=np.int32)
        ctx_tpl_base  = np.full(MAX_CTX, -1, dtype=np.int32)
        ctx_state[0]  = STATE_READY
        ctx_pc[0]     = query_entry_pc

        ctx_alloc_ptr = np.ones(1, dtype=np.int32)
        free_ctx_cur  = np.zeros(1, dtype=np.int32)
        free_ctx_cnt  = 0

        b_ctx_state     = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_state)
        b_ctx_pc        = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_pc)
        b_ctx_susp_flag = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_susp_flag)
        b_ctx_tpl_base  = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_tpl_base)
        b_free_ctx_pool = cl.Buffer(self.ctx, mf.READ_WRITE, size=MAX_CTX * 4)
        b_free_ctx_cur  = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=free_ctx_cur)
        b_free_ctx_cnt  = cl.Buffer(self.ctx, mf.READ_WRITE, size=256)
        b_ctx_alloc_ptr = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_alloc_ptr)

        # (B) Unified Heap (2 spaces: active & backup)
        heap_host = np.full(MAX_HEAP, make_atom(FID_NIL), dtype=np.int32)
        heap_host[:init_heap_len] = init_heap_arr
        b_heap_active  = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=heap_host)
        b_heap_backup  = cl.Buffer(self.ctx, mf.READ_WRITE, size=MAX_HEAP * 4)
        heap_alloc_ptr = np.array([init_heap_len], dtype=np.int32)
        b_heap_ptr     = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=heap_alloc_ptr)

        # (C) Context-private Register File (MAX_CTX * 24 words)
        reg_file = np.full(MAX_CTX * FRAME_SIZE, make_atom(FID_NIL), dtype=np.int32)
        for a_idx, w in enumerate(tagged_call_args):
            reg_file[a_idx] = w
        b_reg_file = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=reg_file)

        # (D) Micro-instruction & constant tables (padded to page boundary)
        def pad_inst(arr):
            if len(arr) < 4096:
                return np.pad(arr, (0, 4096 - len(arr)), constant_values=-2)
            return arr

        b_i_op   = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(inst_op))
        b_i_a0   = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(inst_a0))
        b_i_a1   = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(inst_a1))
        b_i_out  = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(inst_out))
        b_i_ok   = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(inst_ok))
        b_i_fail = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(inst_fail))
        b_tpl    = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(tpl_pool))
        b_const  = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(const_pool))

        # (E) Query roots & flags
        qvar_arr     = np.array(tagged_query_vars if len(tagged_query_vars) > 0 else [make_atom(FID_NIL)], dtype=np.int32)
        b_qvar_words = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=qvar_arr)
        b_obj_marks = cl.Buffer(self.ctx, mf.READ_WRITE, size=MAX_HEAP * 4)

        status_flag = np.zeros(8, dtype=np.int32)
        active_flag = np.zeros(1, dtype=np.int32)
        b_status    = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=status_flag)
        b_active    = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=active_flag)

        gc_buffers = {
            "ctx_state":      b_ctx_state,
            "reg_file":       b_reg_file,
            "qvar_words":     b_qvar_words,
            "heap_alloc_ptr": b_heap_ptr,
            "obj_marks":      b_obj_marks,
            "free_ctx_pool":  b_free_ctx_pool,
            "free_ctx_cur":   b_free_ctx_cur,
            "free_ctx_cnt":   b_free_ctx_cnt,
        }

        self.prev_heap_sampled = None
        self.prev_heap_stride = 1
        self.hist_ready.fill(0)
        self.hist_suspend.fill(0)
        vis_ctx_np  = np.zeros(256 * 192, dtype=np.int32)
        #vis_heap_cap = min(MAX_HEAP, 256 * 192 * 32)
        #vis_heap_np  = np.zeros(vis_heap_cap, dtype=np.int32)
        vis_heap_np  = np.zeros(MAX_HEAP, dtype=np.int32)

        t0 = time.perf_counter()
        step = 0
        gc_count = 0

        while True:
            step += 1
            active_flag.fill(0)
            cl.enqueue_copy(self.queue, b_active, active_flag)

            self.knl_micro(
                self.queue, (MAX_CTX,), None,
                np.int32(step),
                b_ctx_state, b_ctx_pc, b_ctx_susp_flag, b_ctx_tpl_base,
                b_free_ctx_pool, b_free_ctx_cur, np.int32(free_ctx_cnt),
                b_ctx_alloc_ptr, np.int32(MAX_CTX),
                b_heap_active, b_heap_ptr, np.int32(MAX_HEAP),
                b_reg_file,
                b_i_op, b_i_a0, b_i_a1, b_i_out, b_i_ok, b_i_fail, b_tpl, b_const,
                b_status, b_active
            )

            if step % 1 == 0:
                cl.enqueue_copy(self.queue, ctx_alloc_ptr,  b_ctx_alloc_ptr)
                cl.enqueue_copy(self.queue, heap_alloc_ptr, b_heap_ptr)
                cl.enqueue_copy(self.queue, free_ctx_cur,   b_free_ctx_cur).wait()

                need_ctx  = ((ctx_alloc_ptr.item(0)  > ctx_limit) and
                             (free_ctx_cur.item(0) >= free_ctx_cnt))
                need_heap = (heap_alloc_ptr.item(0) > current_gc_limit)

                if need_ctx or need_heap:
                    free_ctx_cnt, surviving = self.run_gc(
                        gc_buffers, b_heap_active, b_heap_backup,
                        min(int(ctx_alloc_ptr.item(0)), MAX_CTX),
                        min(int(heap_alloc_ptr.item(0)), MAX_HEAP),
                        num_query_vars
                    )
                    b_heap_active, b_heap_backup = b_heap_backup, b_heap_active
                    current_gc_limit = min(max(GC_HEAP_LIMIT, surviving * 2), GC_HARD_LIMIT)
                    gc_count += 1
            # visualization
            if steps_per_frame > 0 and step % steps_per_frame == 0:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                cl.enqueue_copy(self.queue, heap_alloc_ptr, b_heap_ptr)
                cl.enqueue_copy(self.queue, vis_ctx_np,     b_ctx_state)
                cl.enqueue_copy(self.queue, vis_heap_np,    b_heap_active).wait()
                cur_ms = (time.perf_counter() - t0) * 1000.0
                self.render_dashboard(
                    vis_ctx_np, vis_heap_np, int(heap_alloc_ptr.item(0)),
                    step, cur_ms, gc_count
                )
                self.clock.tick(60)
            cl.enqueue_copy(self.queue, active_flag, b_active).wait()
            if active_flag.item(0) == 0:
                break
        self.queue.finish()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cl.enqueue_copy(self.queue, status_flag,    b_status)
        cl.enqueue_copy(self.queue, ctx_alloc_ptr,  b_ctx_alloc_ptr)
        cl.enqueue_copy(self.queue, heap_alloc_ptr, b_heap_ptr)
        cl.enqueue_copy(self.queue, qvar_arr,       b_qvar_words).wait()
        used_heap = min(int(heap_alloc_ptr.item(0)), MAX_HEAP)
        res_heap  = np.zeros(used_heap, dtype=np.int32)
        cl.enqueue_copy(self.queue, res_heap, b_heap_active).wait()
        bindings = {}
        for name, qword in zip(query_var_names, qvar_arr):
            bindings[name] = self.extract_term(int(qword), res_heap)
        st_code = int(status_flag.item(0))
        status_str = ("fail" if st_code == PC_FAIL else
                      "error: context pool exhausted" if st_code == PC_ERROR_NO_CTX else
                      "error: frame variables exceeded" if st_code == PC_ERROR_NO_VARS else
                      "error: heap overflow" if st_code == PC_ERROR_NO_HEAP else
                      "success")
        logger.info(
            f"[GHC GPU VM] Done: status={status_str} (code={st_code}), steps={step}, "
            f"peak_ctx={ctx_alloc_ptr.item(0)} / {MAX_CTX}, "
            f"heap={used_heap} / {MAX_HEAP}, gc={gc_count}, time={elapsed_ms:.2f}ms"
        )
        if self.gif_path and len(self.gif_frames) > 0:
            logger.info(f"[GIF] Saving {len(self.gif_frames)} frames to {self.gif_path}")
            # each frames are 50msec, but last frame is 1 second
            durations = [50] * (len(self.gif_frames) - 1) + [1000]
            self.gif_frames[0].save(
                self.gif_path,
                save_all=True,
                append_images=self.gif_frames[1:],
                duration=durations,
                loop=0         # 0 : inifinite loop
            )
            logger.info(f"[GIF] Saved {len(self.gif_frames)} frames to {self.gif_path}")
            self.gif_frames.clear()
        if status_str != "success":
            status_i = status_flag.item(1)
            status_pc = status_flag.item(2)
            status_op = status_flag.item(3)
            status_a0 = status_flag.item(4)
            status_a1 = status_flag.item(5)
            status_out = status_flag.item(6)
            logger.info(f"[GHC GPU VM] Done: "
                        f"i={status_i} "
                        f"pc={status_pc} "
                        f"op={status_op} "
                        f"a0={status_a0} "
                        f"a1={status_a1} "
                        f"out={status_out}")
        return {
            "status": status_str,
            "steps": step,
            "contexts": int(ctx_alloc_ptr.item(0)),
            "gc_count": gc_count,
            "elapsed_ms": round(elapsed_ms, 2),
            "bindings": bindings,
        }

    def serve_forever(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.host, self.port))
            srv.listen(5)
            srv.settimeout(0.5)
            logger.info(f"[GHC GPU VM] Listening on {self.host}:{self.port} ...")

            while self.running:
                if self.has_gui:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            self.running = False
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue

                with conn:
                    logger.info("[GHC GPU VM] accept connection")
                    buf = b""
                    while not buf.endswith(b"\n"):
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        buf += chunk
                    if not buf:
                        continue
                    try:
                        payload = json.loads(buf.decode("utf-8"))
                        result = self.execute_program(payload)
                    except Exception as e:
                        logger.exception("[GHC GPU VM] Execution error")
                        result = {
                            "status": "error", "message": str(e),
                            "steps": 0, "contexts": 0, "gc_count": 0,
                            "elapsed_ms": 0, "bindings": {}
                        }
                    resp_bytes = (json.dumps(result) + "\n").encode("utf-8")
                    conn.sendall(resp_bytes)
        if self.has_gui:
            pygame.quit()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GHC GPU VM Server")
    parser.add_argument(
        "--headless", "--no-gui",
        action="store_true", default=False,
        help="headless mode (no GUI)")
    parser.add_argument(
        "--gif",
        default=None,
        help="GIF movie file path to write")
    args = parser.parse_args()
    server = GhcGpuServer(has_gui=not args.headless,
                          gif_path=args.gif)
    server.serve_forever()
