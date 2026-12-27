import json
import logging
import os
import socket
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
MAX_CTX  = 4194304    # 4M Contexts
MAX_HEAP = 67108864   # 64M Heap (128MB)
MAX_VARS = 67108864   # 64M variables slot

FRAME_SIZE = 24

STATE_FREE    = 0
STATE_READY   = 1
STATE_SUSPEND = 2
STATE_SPAWNED = 3

PC_DONE = -1
PC_FAIL = -2

WIDTH  = 1024
HEIGHT = 512

class GhcGpuServer:
    def __init__(self, host="127.0.0.1", port=9999,
                 kernel_path=os.path.join(
                     os.path.dirname(__file__),
                     "vm_kernel.cl")):
        self.record_gif = True
        self.gif_frames = []
        self.gif_path = "dashboard.gif"
        self.host = host
        self.port = port
        self.running = True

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
        self.knl_gc_roots      = cl.Kernel(self.prg, "gc_mark_roots")
        self.knl_gc_prop       = cl.Kernel(self.prg, "gc_mark_propagate")
        self.knl_gc_sweep_pack = cl.Kernel(self.prg, "gc_sweep_and_pack")

        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("GHC VM on GPU (OpenCL + GPU-Resident Parallel GC)")
        self.clock = pygame.time.Clock()

        self.hist_ready   = np.zeros(WIDTH, dtype=np.int32)
        self.hist_suspend = np.zeros(WIDTH, dtype=np.int32)

    def render_dashboard(self, ctx_state_arr, bind_arr, step, elapsed_ms, gc_count):
        panel_w = WIDTH // 2
        panel_h = (HEIGHT * 3) // 4
        graph_h = HEIGHT - panel_h
        sub_w, sub_h = panel_w // 2, panel_h // 2

        canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

        c_slice = ctx_state_arr[: sub_w * sub_h].reshape((sub_h, sub_w))
        ctx_rgb = np.zeros((sub_h, sub_w, 3), dtype=np.uint8)
        ctx_rgb[c_slice == STATE_FREE]    = [15, 18, 25]
        ctx_rgb[c_slice == STATE_READY]   = [40, 230, 110]
        ctx_rgb[c_slice == STATE_SUSPEND] = [255, 140, 30]
        ctx_rgb[c_slice == STATE_SPAWNED] = [255, 255, 255]
        canvas[:panel_h, :panel_w] = np.repeat(np.repeat(ctx_rgb, 2, axis=0), 2, axis=1)

        b_slice = bind_arr[: sub_w * sub_h].reshape((sub_h, sub_w))
        u32 = b_slice.view(np.uint32)
        hashed = (u32 * np.uint32(2654435761)) ^ (u32 >> np.uint32(16))

        var_rgb = np.zeros((sub_h, sub_w, 3), dtype=np.uint8)
        bound_mask = (b_slice != -1)
        var_rgb[~bound_mask] = [18, 22, 32]
        var_rgb[bound_mask, 0] = (hashed[bound_mask] & 0xFF).astype(np.uint8)
        var_rgb[bound_mask, 1] = ((hashed[bound_mask] >> 8) & 0xFF).astype(np.uint8)
        var_rgb[bound_mask, 2] = (((hashed[bound_mask] >> 16) & 0x7F) + 128).astype(np.uint8)
        canvas[:panel_h, panel_w:] = np.repeat(np.repeat(var_rgb, 2, axis=0), 2, axis=1)

        n_ready   = int(np.count_nonzero((ctx_state_arr == STATE_READY) | (ctx_state_arr == STATE_SPAWNED)))
        n_suspend = int(np.count_nonzero(ctx_state_arr == STATE_SUSPEND))

        self.hist_ready[:-1]   = self.hist_ready[1:]
        self.hist_suspend[:-1] = self.hist_suspend[1:]
        self.hist_ready[-1]    = n_ready
        self.hist_suspend[-1]  = n_suspend

        canvas[panel_h:, :]       = [10, 12, 18]
        canvas[panel_h, :]        = [80, 90, 110]
        canvas[:panel_h, panel_w] = [80, 90, 110]

        max_val = max(int(np.max(self.hist_ready + self.hist_suspend)), 16)
        y_coords = np.arange(graph_h)[::-1, None]

        h_r = ((self.hist_ready / max_val) * (graph_h - 8)).astype(np.int32)[None, :]
        h_s = (((self.hist_ready + self.hist_suspend) / max_val) * (graph_h - 8)).astype(np.int32)[None, :]

        graph_area = canvas[panel_h:, :]
        graph_area[y_coords < h_s] = [220, 110, 20]
        graph_area[y_coords < h_r] = [40, 220, 110]

        surf = pygame.surfarray.make_surface(np.transpose(canvas, (1, 0, 2)))
        self.screen.blit(surf, (0, 0))
        pygame.display.set_caption(
            f"GHC VM on GPU | Step: {step} | Ready: {n_ready} | Susp: {n_suspend} | GC: {gc_count} | {elapsed_ms:.1f}ms"
        )
        if self.record_gif:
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

    def run_gc_and_repack(self, bufs, ctx_used, init_heap_len, heap_used, init_var_len, var_used, num_query_vars):
        """Stop-the-World mark & sweep"""
        t_gc = time.perf_counter()

        cl.enqueue_fill_buffer(self.queue, bufs["heap_mark"], np.int32(0), 0, heap_used * 4)
        cl.enqueue_fill_buffer(self.queue, bufs["var_mark"],  np.int32(0), 0, var_used * 4)
        zeros_1 = np.zeros(1, dtype=np.int32)
        cl.enqueue_copy(self.queue, bufs["free_ctx_cnt"],  zeros_1)
        cl.enqueue_copy(self.queue, bufs["free_heap_cnt"], zeros_1)
        cl.enqueue_copy(self.queue, bufs["free_var_cnt"],  zeros_1)

        changed = np.zeros(1, dtype=np.int32)
        self.knl_gc_roots(
            self.queue, (max(ctx_used, num_query_vars),), None,
            bufs["ctx_state"], bufs["ctx_pc"], bufs["ctx_fp"], np.int32(ctx_used),
            bufs["i_op"], bufs["i_a0"], bufs["i_a1"], bufs["v2n"],
            np.int32(num_query_vars), bufs["qvar_nodes"],
            bufs["heap_mark"], bufs["var_mark"], bufs["changed"]
        )

        prop_iters = 0
        BATCH = 8
        MAX_PROP_ITERS = 65536
        while True:
            changed.fill(0)
            cl.enqueue_copy(self.queue, bufs["changed"], changed)
            for _ in range(BATCH):
                self.knl_gc_prop(
                    self.queue, (heap_used,), None,
                    bufs["t_tag"], bufs["t_val"], bufs["t_ari"],
                    bufs["ta0"], bufs["ta1"], bufs["ta2"], bufs["ta3"],
                    bufs["bind"], np.int32(heap_used),
                    bufs["heap_mark"], bufs["var_mark"], bufs["changed"]
                )
            cl.enqueue_copy(self.queue, changed, bufs["changed"])
            prop_iters += BATCH
            if changed.item(0) == 0 or prop_iters > MAX_PROP_ITERS:
                break
        if changed.item(0) != 0:
            logger.error("[GPU-GC] Mark propagation did not converge! Aborting sweep to prevent corruption.")
            return 0, 0, 0

        init_frames  = init_var_len // FRAME_SIZE
        total_frames = var_used // FRAME_SIZE
        grid_n = max(ctx_used, heap_used, total_frames)

        self.knl_gc_sweep_pack(
            self.queue, (grid_n,), None,
            np.int32(ctx_used), bufs["ctx_state"], bufs["free_ctx_pool"], bufs["free_ctx_cnt"],
            np.int32(init_heap_len), np.int32(heap_used), bufs["heap_mark"], bufs["free_heap_pool"], bufs["free_heap_cnt"],
            np.int32(init_frames), np.int32(total_frames), bufs["var_mark"], bufs["bind"], bufs["free_var_pool"], bufs["free_var_cnt"]
        )

        c_cnt = np.zeros(1, dtype=np.int32)
        h_cnt = np.zeros(1, dtype=np.int32)
        v_cnt = np.zeros(1, dtype=np.int32)
        cl.enqueue_copy(self.queue, c_cnt, bufs["free_ctx_cnt"])
        cl.enqueue_copy(self.queue, h_cnt, bufs["free_heap_cnt"])
        cl.enqueue_copy(self.queue, v_cnt, bufs["free_var_cnt"])
        cl.enqueue_copy(self.queue, bufs["free_ctx_cur"],  zeros_1)
        cl.enqueue_copy(self.queue, bufs["free_heap_cur"], zeros_1)
        cl.enqueue_copy(self.queue, bufs["free_var_cur"],  zeros_1)
        gc_ms = (time.perf_counter() - t_gc) * 1000.0
        logger.info(
            f"[GPU-GC] {gc_ms:.2f}ms (iters={prop_iters}, "
            f"recycled ctx={c_cnt.item(0)}, heap={h_cnt.item(0)}, frames={v_cnt.item(0)})"
        )
        return int(c_cnt.item(0)), int(h_cnt.item(0)), int(v_cnt.item(0))


    def execute_program(self, payload):
        ctx_limit  = min(MAX_CTX  * 0.65, 262144)
        heap_limit = min(MAX_HEAP * 0.65, 2097152)
        var_limit  = min(MAX_VARS * 0.65, 4194304)
        mf = cl.mem_flags

        inst_op   = np.array(payload["inst_op"],   dtype=np.int32)
        inst_a0   = np.array(payload["inst_a0"],   dtype=np.int32)
        inst_a1   = np.array(payload["inst_a1"],   dtype=np.int32)
        inst_out  = np.array(payload["inst_out"],  dtype=np.int32)
        inst_ok   = np.array(payload["inst_ok"],   dtype=np.int32)
        inst_fail = np.array(payload["inst_fail"], dtype=np.int32)
        tpl_raw   = payload.get("arg_tpl_pool", list())
        tpl_pool  = np.array(tpl_raw, dtype=np.int32) if len(tpl_raw) > 0 else np.zeros(1, dtype=np.int32)

        init_tag  = np.array(payload["tag"],   dtype=np.int32)
        init_val  = np.array(payload["val"],   dtype=np.int32)
        init_ari  = np.array(payload["arity"], dtype=np.int32)
        init_a0   = np.array(payload["arg0"],  dtype=np.int32)
        init_a1   = np.array(payload["arg1"],  dtype=np.int32)
        init_a2   = np.array(payload.get("arg2", [-1] * len(init_tag)), dtype=np.int32)
        init_a3   = np.array(payload.get("arg3", [-1] * len(init_tag)), dtype=np.int32)
        init_heap_len = len(init_tag)

        query_entry_pc  = int(payload["query_entry_pc"])
        init_call_args  = payload["init_call_args"]
        num_query_vars  = int(payload["num_query_vars"])
        query_var_names = payload["query_var_names"]
        query_var_nodes = payload["query_var_nodes"]
        steps_per_frame = int(payload.get("steps_per_frame", 10))

        # (A) context array & pool
        ctx_state     = np.zeros(MAX_CTX, dtype=np.int32)
        ctx_pc        = np.zeros(MAX_CTX, dtype=np.int32)
        ctx_fp        = np.zeros(MAX_CTX, dtype=np.int32)
        ctx_susp_flag = np.zeros(MAX_CTX, dtype=np.int32)
        ctx_tpl_base  = np.full(MAX_CTX, -1, dtype=np.int32)

        ctx_state[0] = STATE_READY
        ctx_pc[0]    = query_entry_pc
        ctx_fp[0]    = num_query_vars

        ctx_alloc_ptr = np.ones(1, dtype=np.int32)
        free_ctx_cur  = np.zeros(1, dtype=np.int32)
        free_ctx_cnt  = 0

        b_ctx_state     = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_state)
        b_ctx_pc        = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_pc)
        b_ctx_fp        = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_fp)
        b_ctx_susp_flag = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_susp_flag)
        b_ctx_tpl_base  = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_tpl_base)
        b_free_ctx_pool = cl.Buffer(self.ctx, mf.READ_WRITE, size=MAX_CTX * 4)
        b_free_ctx_cur  = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=free_ctx_cur)
        b_free_ctx_cnt  = cl.Buffer(self.ctx, mf.READ_WRITE, size=4)
        b_ctx_alloc_ptr = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_alloc_ptr)

        # (B) term heaps & pool
        t_tag = np.zeros(MAX_HEAP, dtype=np.int32)
        t_val = np.zeros(MAX_HEAP, dtype=np.int32)
        t_ari = np.zeros(MAX_HEAP, dtype=np.int32)
        t_a0  = np.full(MAX_HEAP, -1, dtype=np.int32)
        t_a1  = np.full(MAX_HEAP, -1, dtype=np.int32)
        t_a2  = np.full(MAX_HEAP, -1, dtype=np.int32)
        t_a3  = np.full(MAX_HEAP, -1, dtype=np.int32)

        t_tag[:init_heap_len] = init_tag
        t_val[:init_heap_len] = init_val
        t_ari[:init_heap_len] = init_ari
        t_a0[:init_heap_len]  = init_a0
        t_a1[:init_heap_len]  = init_a1
        t_a2[:init_heap_len]  = init_a2
        t_a3[:init_heap_len]  = init_a3

        heap_alloc_ptr = np.array([init_heap_len], dtype=np.int32)
        free_heap_cur  = np.zeros(1, dtype=np.int32)
        free_heap_cnt  = 0

        b_t_tag          = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=t_tag)
        b_t_val          = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=t_val)
        b_t_ari          = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=t_ari)
        b_ta0            = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=t_a0)
        b_ta1            = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=t_a1)
        b_ta2            = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=t_a2)
        b_ta3            = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=t_a3)
        b_free_heap_pool = cl.Buffer(self.ctx, mf.READ_WRITE, size=MAX_HEAP * 4)
        b_free_heap_cur  = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=free_heap_cur)
        b_free_heap_cnt  = cl.Buffer(self.ctx, mf.READ_WRITE, size=4)
        b_heap_ptr       = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=heap_alloc_ptr)

        # (C) variables bindings & pool
        env_bind    = np.full(MAX_VARS, -1, dtype=np.int32)
        var_to_node = np.full(MAX_VARS, -1, dtype=np.int32)

        for v_idx, h_node in enumerate(query_var_nodes):
            var_to_node[v_idx] = h_node
        init_arity = len(init_call_args)
        for a_idx, h_node in enumerate(init_call_args):
            var_to_node[num_query_vars + a_idx] = h_node

        raw_init_vars = num_query_vars + init_arity
        init_var_len  = ((raw_init_vars + FRAME_SIZE - 1) // FRAME_SIZE) * FRAME_SIZE
        var_alloc_ptr = np.array([init_var_len], dtype=np.int32)
        free_var_cur  = np.zeros(1, dtype=np.int32)
        free_var_cnt  = 0

        b_bind          = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=env_bind)
        b_v2n           = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=var_to_node)
        b_free_var_pool = cl.Buffer(self.ctx, mf.READ_WRITE, size=(MAX_VARS // FRAME_SIZE + 1) * 4)
        b_free_var_cur  = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=free_var_cur)
        b_free_var_cnt  = cl.Buffer(self.ctx, mf.READ_WRITE, size=4)
        b_var_ptr       = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=var_alloc_ptr)

        # (D) micro operation table
        b_i_op   = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=inst_op)
        b_i_a0   = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=inst_a0)
        b_i_a1   = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=inst_a1)
        b_i_out  = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=inst_out)
        b_i_ok   = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=inst_ok)
        b_i_fail = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=inst_fail)
        b_tpl    = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=tpl_pool)

        # (E) GC work area & flags
        b_heap_mark  = cl.Buffer(self.ctx, mf.READ_WRITE, size=MAX_HEAP * 4)
        b_var_mark   = cl.Buffer(self.ctx, mf.READ_WRITE, size=MAX_VARS * 4)
        qvar_arr     = np.array(query_var_nodes if len(query_var_nodes) > 0 else [-1], dtype=np.int32)
        b_qvar_nodes = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=qvar_arr)
        b_changed    = cl.Buffer(self.ctx, mf.READ_WRITE, size=4)

        status_flag = np.zeros(1, dtype=np.int32)
        active_flag = np.zeros(1, dtype=np.int32)
        b_status = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=status_flag)
        b_active = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=active_flag)

        gc_buffers = {
            "ctx_state": b_ctx_state, "ctx_pc": b_ctx_pc, "ctx_fp": b_ctx_fp,
            "i_op": b_i_op, "i_a0": b_i_a0, "i_a1": b_i_a1,
            "v2n": b_v2n, "qvar_nodes": b_qvar_nodes,
            "heap_mark": b_heap_mark, "var_mark": b_var_mark, "changed": b_changed,
            "t_tag": b_t_tag, "t_val": b_t_val, "t_ari": b_t_ari,
            "ta0": b_ta0, "ta1": b_ta1, "ta2": b_ta2, "ta3": b_ta3,
            "bind": b_bind,
            "free_ctx_pool": b_free_ctx_pool, "free_ctx_cur": b_free_ctx_cur, "free_ctx_cnt": b_free_ctx_cnt,
            "free_heap_pool": b_free_heap_pool, "free_heap_cur": b_free_heap_cur, "free_heap_cnt": b_free_heap_cnt,
            "free_var_pool": b_free_var_pool, "free_var_cur": b_free_var_cur, "free_var_cnt": b_free_var_cnt,
        }

        self.hist_ready.fill(0)
        self.hist_suspend.fill(0)
        vis_ctx_np  = np.zeros(256 * 192, dtype=np.int32)
        vis_bind_np = np.full(256 * 192, -1, dtype=np.int32)

        t0 = time.perf_counter()
        step = 0
        gc_count = 0

        while True:
            step += 1
            active_flag.fill(0)
            cl.enqueue_copy(self.queue, b_active, active_flag)

            self.knl_micro(
                self.queue, (MAX_CTX,), None,
                b_ctx_state, b_ctx_pc, b_ctx_fp, b_ctx_susp_flag, b_ctx_tpl_base,
                b_free_ctx_pool, b_free_ctx_cur, np.int32(free_ctx_cnt),
                b_ctx_alloc_ptr, np.int32(MAX_CTX),
                b_t_tag, b_t_val, b_t_ari, b_ta0, b_ta1, b_ta2, b_ta3,
                b_free_heap_pool, b_free_heap_cur, np.int32(free_heap_cnt),
                b_heap_ptr, np.int32(MAX_HEAP),
                b_bind, b_v2n,
                b_free_var_pool, b_free_var_cur, np.int32(free_var_cnt),
                b_var_ptr, np.int32(MAX_VARS),
                b_i_op, b_i_a0, b_i_a1, b_i_out, b_i_ok, b_i_fail, b_tpl,
                b_status, b_active
            )

            if step % 5 == 0:
                cl.enqueue_copy(self.queue, ctx_alloc_ptr,  b_ctx_alloc_ptr)
                cl.enqueue_copy(self.queue, heap_alloc_ptr, b_heap_ptr)
                cl.enqueue_copy(self.queue, var_alloc_ptr,  b_var_ptr)
                cl.enqueue_copy(self.queue, free_ctx_cur,   b_free_ctx_cur)
                cl.enqueue_copy(self.queue, free_heap_cur,  b_free_heap_cur)
                cl.enqueue_copy(self.queue, free_var_cur,   b_free_var_cur)

                need_ctx  = (ctx_alloc_ptr.item(0)  > ctx_limit)  and (free_ctx_cur.item(0)  >= free_ctx_cnt)
                need_heap = (heap_alloc_ptr.item(0) > heap_limit) and (free_heap_cur.item(0) >= free_heap_cnt)
                need_var  = (var_alloc_ptr.item(0)  > var_limit)  and (free_var_cur.item(0)  >= free_var_cnt)

                if need_ctx or need_heap or need_var:
                    free_ctx_cnt, free_heap_cnt, free_var_cnt = self.run_gc_and_repack(
                        gc_buffers,
                        min(int(ctx_alloc_ptr.item(0)), MAX_CTX),
                        init_heap_len, min(int(heap_alloc_ptr.item(0)), MAX_HEAP),
                        init_var_len,  min(int(var_alloc_ptr.item(0)),  MAX_VARS),
                        num_query_vars
                    )
                    gc_count += 1

            # visualization
            if steps_per_frame > 0 and step % steps_per_frame == 0:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                cl.enqueue_copy(self.queue, vis_ctx_np, b_ctx_state)
                cl.enqueue_copy(self.queue, vis_bind_np, b_bind)
                cur_ms = (time.perf_counter() - t0) * 1000.0
                self.render_dashboard(vis_ctx_np, vis_bind_np, step, cur_ms, gc_count)
                self.clock.tick(60)

            cl.enqueue_copy(self.queue, active_flag, b_active)
            if active_flag.item(0) == 0 or not self.running:
                break
        self.queue.finish()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        cl.enqueue_copy(self.queue, status_flag, b_status)
        cl.enqueue_copy(self.queue, ctx_alloc_ptr, b_ctx_alloc_ptr)
        cl.enqueue_copy(self.queue, heap_alloc_ptr, b_heap_ptr)
        cl.enqueue_copy(self.queue, var_alloc_ptr, b_var_ptr)

        used_heap = min(int(heap_alloc_ptr.item(0)), MAX_HEAP)
        used_vars = min(int(var_alloc_ptr.item(0)), MAX_VARS)

        res_tag  = np.zeros(used_heap, dtype=np.int32)
        res_val  = np.zeros(used_heap, dtype=np.int32)
        res_ari  = np.zeros(used_heap, dtype=np.int32)
        res_a0   = np.zeros(used_heap, dtype=np.int32)
        res_a1   = np.zeros(used_heap, dtype=np.int32)
        res_a2   = np.zeros(used_heap, dtype=np.int32)
        res_a3   = np.zeros(used_heap, dtype=np.int32)
        res_bind = np.zeros(used_vars, dtype=np.int32)

        cl.enqueue_copy(self.queue, res_tag,  b_t_tag)
        cl.enqueue_copy(self.queue, res_val,  b_t_val)
        cl.enqueue_copy(self.queue, res_ari,  b_t_ari)
        cl.enqueue_copy(self.queue, res_a0,   b_ta0)
        cl.enqueue_copy(self.queue, res_a1,   b_ta1)
        cl.enqueue_copy(self.queue, res_a2,   b_ta2)
        cl.enqueue_copy(self.queue, res_a3,   b_ta3)
        cl.enqueue_copy(self.queue, res_bind, b_bind)

        cl.enqueue_copy(self.queue, vis_ctx_np, b_ctx_state)
        cl.enqueue_copy(self.queue, vis_bind_np, b_bind)
        self.render_dashboard(vis_ctx_np, vis_bind_np, step, elapsed_ms, gc_count)

        bindings = {}
        for name, qnode in zip(query_var_names, query_var_nodes):
            bindings[name] = self.extract_term(
                qnode, res_tag, res_val, res_ari, res_a0, res_a1, res_a2, res_a3, res_bind
            )

        status_str = "fail" if status_flag.item(0) == PC_FAIL else "success"
        logger.info(
            f"[GHC GPU VM] Done: status={status_str}, steps={step}, "
            f"peak_ctx={ctx_alloc_ptr.item(0)}, heap={used_heap}, vars={used_vars}, gc={gc_count}, time={elapsed_ms:.2f}ms"
        )

        if self.record_gif and len(self.gif_frames) > 0:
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
        pygame.quit()

if __name__ == "__main__":
    server = GhcGpuServer()
    server.serve_forever()
