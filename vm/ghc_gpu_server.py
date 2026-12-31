import json
import logging
import os
import socket
import time
import numpy as np
import pyopencl as cl
import pygame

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

# 命令テーブルを最小 4096 要素（16KBページ単位）にパディングしてページ境界を分離
def pad_inst(arr):
    if len(arr) < 4096:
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
    def __init__(self, host="127.0.0.1", port=9999, kernel_path=None):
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
        self.knl_copy_gc       = cl.Kernel(self.prg, "copy_gc")
        self.knl_repack_pools  = cl.Kernel(self.prg, "gc_repack_pools")

        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("GHC VM on GPU (OpenCL + Copying GC)")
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

    def run_gc_and_repack(self, bufs, heap_active, heap_backup,
                          ctx_used, init_heap_len, heap_used, init_var_len, var_used, num_query_vars):
        """Copying GC"""
        t_gc = time.perf_counter()

        zeros_1 = np.zeros(1, dtype=np.int32)
        cl.enqueue_copy(self.queue, bufs["free_ctx_cnt"], zeros_1)
        cl.enqueue_copy(self.queue, bufs["free_var_cnt"], zeros_1)

        self.knl_copy_gc(
            self.queue, (1,), None,
            np.int32(init_heap_len),
            np.int32(num_query_vars),
            bufs["qvar_nodes"],
            np.int32(ctx_used),
            bufs["ctx_state"],
            bufs["ctx_fp"],
            bufs["ctx_nvars"],
            bufs["v2n"],
            bufs["frame_mark"],
            bufs["bind"],
            np.int32(heap_used),
            heap_active["tag"], heap_active["val"], heap_active["arity"],
            heap_active["arg0"], heap_active["arg1"], heap_active["arg2"], heap_active["arg3"],
            heap_backup["tag"], heap_backup["val"], heap_backup["arity"],
            heap_backup["arg0"], heap_backup["arg1"], heap_backup["arg2"], heap_backup["arg3"],
            bufs["heap_alloc_ptr"]
        ).wait()

        init_frames = (init_var_len + FRAME_SIZE - 1) // FRAME_SIZE
        # total_frames = (var_used + FRAME_SIZE - 1) // FRAME_SIZE
        total_frames = min((var_used + FRAME_SIZE * 2) // FRAME_SIZE, MAX_VARS // FRAME_SIZE)
        grid_n = max(ctx_used, total_frames, 1)

        self.knl_repack_pools(
            self.queue, (grid_n,), None,
            np.int32(ctx_used),
            bufs["ctx_state"],
            bufs["free_ctx_pool"],
            bufs["free_ctx_cnt"],
            np.int32(init_frames),
            np.int32(total_frames),
            bufs["frame_mark"],
            bufs["bind"],
            bufs["v2n"],
            bufs["free_var_pool"],
            bufs["free_var_cnt"]
        )

        c_cnt     = np.zeros(1, dtype=np.int32)
        v_cnt     = np.zeros(1, dtype=np.int32)
        after_ptr = np.zeros(1, dtype=np.int32)

        cl.enqueue_copy(self.queue, c_cnt,     bufs["free_ctx_cnt"])
        cl.enqueue_copy(self.queue, v_cnt,     bufs["free_var_cnt"])
        cl.enqueue_copy(self.queue, after_ptr, bufs["heap_alloc_ptr"])
        cl.enqueue_copy(self.queue, bufs["free_ctx_cur"], zeros_1)
        cl.enqueue_copy(self.queue, bufs["free_var_cur"], zeros_1)
        self.queue.finish()

        surviving = int(after_ptr.item(0))
        reclaimed = heap_used - surviving
        gc_ms = (time.perf_counter() - t_gc) * 1000.0

        logger.info(
            f"[GPU-GC] {gc_ms:.2f}ms | heap: {heap_used} -> {surviving} "
            f"(reclaimed: {reclaimed}, {reclaimed / max(heap_used, 1) * 100:.1f}%) | "
            f"recycled ctx={c_cnt.item(0)}, frames={v_cnt.item(0)}"
        )
        return int(c_cnt.item(0)), int(v_cnt.item(0)), surviving

    def execute_program(self, payload):
        current_gc_limit = GC_HEAP_LIMIT
        #ctx_limit  = min(MAX_CTX  * 0.65, 262144)
        #heap_limit = min(MAX_HEAP * 0.65, 2097152)
        #var_limit  = min(MAX_VARS * 0.65, 4194304)
        ctx_limit  = MAX_CTX  * 0.65
        heap_limit = MAX_HEAP * 0.65
        var_limit  = MAX_VARS * 0.65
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

        qvar_frames   = max(1, (num_query_vars + FRAME_SIZE - 1) // FRAME_SIZE)
        ctx0_fp       = qvar_frames * FRAME_SIZE        # 24（フレーム1の先頭）
        init_var_len  = ctx0_fp + FRAME_SIZE            # 48（フレーム2から動的確保開始）

        # (A) context array & pool
        ctx_state     = np.zeros(MAX_CTX, dtype=np.int32)
        ctx_pc        = np.zeros(MAX_CTX, dtype=np.int32)
        ctx_fp        = np.zeros(MAX_CTX, dtype=np.int32)
        ctx_susp_flag = np.zeros(MAX_CTX, dtype=np.int32)
        ctx_tpl_base  = np.full(MAX_CTX, -1, dtype=np.int32)
        ctx_nvars     = np.full(MAX_CTX, FRAME_SIZE, dtype=np.int32)
        ctx_state[0] = STATE_READY
        ctx_pc[0]    = query_entry_pc
        ctx_fp[0]    = ctx0_fp

        ctx_alloc_ptr = np.ones(1, dtype=np.int32)
        free_ctx_cur  = np.zeros(1, dtype=np.int32)
        free_ctx_cnt  = 0

        b_ctx_state     = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_state)
        b_ctx_pc        = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_pc)
        b_ctx_fp        = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_fp)
        b_ctx_susp_flag = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_susp_flag)
        b_ctx_tpl_base  = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_tpl_base)
        b_ctx_nvars     = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_nvars)
        b_free_ctx_pool = cl.Buffer(self.ctx, mf.READ_WRITE, size=MAX_CTX * 4)
        b_free_ctx_cur  = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=free_ctx_cur)
        b_free_ctx_cnt  = cl.Buffer(self.ctx, mf.READ_WRITE, size=4)
        b_ctx_alloc_ptr = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ctx_alloc_ptr)

        max_frames   = MAX_VARS // FRAME_SIZE + 1
        frame_mark   = np.zeros(max_frames, dtype=np.int32)
        b_frame_mark = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=frame_mark)

        # (B) term heaps & pool
        heap_active = create_heap_space(self.ctx, self.queue, MAX_HEAP,
                                        init_tag, init_val, init_ari,
                                        init_a0, init_a1, init_a2, init_a3)
        heap_backup = create_heap_space(self.ctx, self.queue, MAX_HEAP,
                                        init_tag, init_val, init_ari,
                                        init_a0, init_a1, init_a2, init_a3)
        heap_alloc_ptr = np.array([init_heap_len], dtype=np.int32)
        b_heap_ptr = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=heap_alloc_ptr)

        # (C) variables bindings & pool
        env_bind    = np.full(MAX_VARS, -1, dtype=np.int32)
        var_to_node = np.full(MAX_VARS, -1, dtype=np.int32)

        for v_idx, h_node in enumerate(query_var_nodes):
            var_to_node[v_idx] = h_node
        init_arity = len(init_call_args)
        for a_idx, h_node in enumerate(init_call_args):
            #var_to_node[num_query_vars + a_idx] = h_node
            var_to_node[ctx0_fp + a_idx] = h_node

        raw_init_vars = num_query_vars + init_arity
        ctx_fp[0]     = init_var_len
        #var_alloc_ptr = np.array([init_var_len + FRAME_SIZE], dtype=np.int32) # 48
        var_alloc_ptr = np.array([init_var_len], dtype=np.int32) # 48
        free_var_cur  = np.zeros(1, dtype=np.int32)
        free_var_cnt  = 0

        b_bind          = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=env_bind)
        b_v2n           = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=var_to_node)
        b_free_var_pool = cl.Buffer(self.ctx, mf.READ_WRITE, size=(MAX_VARS // FRAME_SIZE + 1) * 4)
        b_free_var_cur  = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=free_var_cur)
        b_free_var_cnt  = cl.Buffer(self.ctx, mf.READ_WRITE, size=4)
        b_var_ptr       = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=var_alloc_ptr)

        b_free_var_pool = cl.Buffer(self.ctx, mf.READ_WRITE, size=(MAX_VARS // FRAME_SIZE + 1) * 4)

        # (D) micro operation table
        b_i_op   = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(inst_op))
        b_i_a0   = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(inst_a0))
        b_i_a1   = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(inst_a1))
        b_i_out  = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(inst_out))
        b_i_ok   = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(inst_ok))
        b_i_fail = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(inst_fail))
        b_tpl    = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pad_inst(tpl_pool))

        # (E) GC work area & flags
        qvar_arr     = np.array(query_var_nodes if len(query_var_nodes) > 0 else [-1], dtype=np.int32)
        b_qvar_nodes = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=qvar_arr)

        status_flag = np.zeros(8, dtype=np.int32)
        active_flag = np.zeros(1, dtype=np.int32)
        b_status = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=status_flag)
        b_active = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=active_flag)

        gc_buffers = {
            "ctx_state":      b_ctx_state,
            "ctx_fp":         b_ctx_fp,
            "ctx_nvars":      b_ctx_nvars,
            "v2n":            b_v2n,
            "qvar_nodes":     b_qvar_nodes,
            "frame_mark":     b_frame_mark,
            "bind":           b_bind,
            "heap_alloc_ptr": b_heap_ptr,
            "free_ctx_pool":  b_free_ctx_pool,
            "free_ctx_cur":   b_free_ctx_cur,
            "free_ctx_cnt":   b_free_ctx_cnt,
            "free_var_pool":  b_free_var_pool,
            "free_var_cur":   b_free_var_cur,
            "free_var_cnt":   b_free_var_cnt,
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
                self.queue, (MAX_CTX,), (256,),
                np.int32(step),
                b_ctx_state, b_ctx_pc, b_ctx_fp, b_ctx_susp_flag, b_ctx_tpl_base,
                b_free_ctx_pool, b_free_ctx_cur, np.int32(free_ctx_cnt),
                b_ctx_alloc_ptr, np.int32(MAX_CTX),
                heap_active["tag"], heap_active["val"], heap_active["arity"],
                heap_active["arg0"], heap_active["arg1"],
                heap_active["arg2"], heap_active["arg3"],
                # b_free_heap_pool, b_free_heap_cur, np.int32(free_heap_cnt),
                b_heap_ptr, np.int32(MAX_HEAP),
                b_bind, b_v2n,
                b_free_var_pool, b_free_var_cur, np.int32(free_var_cnt),
                b_var_ptr, np.int32(MAX_VARS),
                b_i_op, b_i_a0, b_i_a1, b_i_out, b_i_ok, b_i_fail, b_tpl,
                b_status, b_active, b_frame_mark
            )

            if step % 1== 0:
                cl.enqueue_copy(self.queue, ctx_alloc_ptr,  b_ctx_alloc_ptr)
                cl.enqueue_copy(self.queue, heap_alloc_ptr, b_heap_ptr)
                cl.enqueue_copy(self.queue, var_alloc_ptr,  b_var_ptr)
                cl.enqueue_copy(self.queue, free_ctx_cur,   b_free_ctx_cur)
                cl.enqueue_copy(self.queue, free_var_cur,   b_free_var_cur)
                self.queue.finish()

                need_ctx  = (ctx_alloc_ptr.item(0)  > ctx_limit)  and (free_ctx_cur.item(0)  >= free_ctx_cnt)
                need_heap = (heap_alloc_ptr.item(0) > current_gc_limit)
                need_var  = (var_alloc_ptr.item(0)  > var_limit)  and (free_var_cur.item(0)  >= free_var_cnt)

                if need_ctx or need_heap or need_var:
                    free_ctx_cnt, free_var_cnt, surviving = self.run_gc_and_repack(
                        gc_buffers, heap_active, heap_backup,
                        min(int(ctx_alloc_ptr.item(0)), MAX_CTX),
                        init_heap_len, min(int(heap_alloc_ptr.item(0)), MAX_HEAP),
                        init_var_len,  min(int(var_alloc_ptr.item(0)),  MAX_VARS),
                        num_query_vars
                    )
                    heap_active, heap_backup = heap_backup, heap_active
                    current_gc_limit = min(max(GC_HEAP_LIMIT, surviving * 2), GC_HARD_LIMIT)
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

            cl.enqueue_copy(self.queue, active_flag, b_active).wait()
            if active_flag.item(0) == 0 or not self.running:
                break
        self.queue.finish()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        cl.enqueue_copy(self.queue, status_flag, b_status)
        cl.enqueue_copy(self.queue, ctx_alloc_ptr, b_ctx_alloc_ptr)
        cl.enqueue_copy(self.queue, heap_alloc_ptr, b_heap_ptr)
        cl.enqueue_copy(self.queue, var_alloc_ptr, b_var_ptr).wait()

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

        cl.enqueue_copy(self.queue, res_tag,  heap_active["tag"])
        cl.enqueue_copy(self.queue, res_val,  heap_active["val"])
        cl.enqueue_copy(self.queue, res_ari,  heap_active["arity"])
        cl.enqueue_copy(self.queue, res_a0,   heap_active["arg0"])
        cl.enqueue_copy(self.queue, res_a1,   heap_active["arg1"])
        cl.enqueue_copy(self.queue, res_a2,   heap_active["arg2"])
        cl.enqueue_copy(self.queue, res_a3,   heap_active["arg3"])
        cl.enqueue_copy(self.queue, res_bind, b_bind)

        cl.enqueue_copy(self.queue, vis_ctx_np, b_ctx_state)
        cl.enqueue_copy(self.queue, vis_bind_np, b_bind)
        self.render_dashboard(vis_ctx_np, vis_bind_np, step, elapsed_ms, gc_count)

        cl.enqueue_copy(self.queue, qvar_arr, b_qvar_nodes)
        self.queue.finish()
        bindings = {}
        for name, qnode in zip(query_var_names, qvar_arr):
            bindings[name] = self.extract_term(
                qnode, res_tag, res_val, res_ari, res_a0, res_a1, res_a2, res_a3, res_bind
            )

        st_code = int(status_flag.item(0))
        if st_code == PC_FAIL:
            err_ctx = np.zeros(MAX_CTX, dtype=np.int32)
            err_pc  = np.zeros(MAX_CTX, dtype=np.int32)
            cl.enqueue_copy(self.queue, err_ctx, b_ctx_state)
            cl.enqueue_copy(self.queue, err_pc,  b_ctx_pc).wait()
            print("Sample PCs at fail:", err_pc[:20])

        if st_code == PC_FAIL:
            print("First PC_FAIL detail (ctx, pc, op, n0, n1, nout, fp):", status_flag[1:])
            n0, n1, nout = status_flag[4], status_flag[5], status_flag[6]
            for lbl, nd in [("a0", n0), ("a1", n1), ("out", nout)]:
                if 0 <= nd < used_heap:
                    t, v = res_tag[nd], res_val[nd]
                    b = res_bind[v] if (t == 0 and 0 <= v < used_vars) else -999
                    print(f"  {lbl}: node={nd} tag={t} val={v} bind={b}")

        status_str = ("fail" if st_code == PC_FAIL else
                      "error: too many contexts" if st_code == PC_ERROR_NO_CTX else
                      "error: too many variables" if st_code == PC_ERROR_NO_VARS else
                      "error: too many heap" if st_code == PC_ERROR_NO_HEAP else
                      "success")
        logger.info(
            f"[GHC GPU VM] Done: status={status_str} (code={st_code}), steps={step}, "
            f"peak_ctx={ctx_alloc_ptr.item(0)} / {MAX_CTX}, "
            f"heap={used_heap} / {MAX_HEAP}, vars={used_vars} / {MAX_VARS}, "
            f"gc={gc_count}, time={elapsed_ms:.2f}ms"
        )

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
