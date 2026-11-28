"""Lightweight Python ctypes interface for MT8183 dual-core VP6 APU."""
import array
from concurrent.futures import ThreadPoolExecutor
import ctypes
from pathlib import Path

try:
    import numpy as _np
except ImportError:
    _np = None

_LIB_PATH = Path(__file__).resolve().parent / "libmtk_apu.so"
_lib = ctypes.CDLL(str(_LIB_PATH) if _LIB_PATH.exists() else "libmtk_apu.so")

# Command / operation flags matching firmware/apu_cmd.h
APU_GEMM_FLAG_OUT_I32 = 1 << 0
APU_GEMM_FLAG_RELU = 1 << 1
APU_GEMM_FLAG_PER_CHANNEL = 1 << 2

APU_VEC_ADD = 0
APU_VEC_MUL = 1
APU_VEC_RELU = 2
APU_VEC_SIGMOID = 3
APU_VEC_SOFTMAX = 4

APU_GRAPH_BO_NONE = 0xFF
APU_GRAPH_FLAG_TCM_PINGPONG = 1 << 0
APU_GRAPH_OP_GEMM_I8 = 1
APU_GRAPH_OP_CONV2D_I8 = 2
APU_GRAPH_OP_DEPTHWISE_CONV2D_I8 = 3
APU_GRAPH_OP_AVGPOOL_I8 = 4
APU_GRAPH_OP_SHIFT_CONCAT_I8 = 5


class ApuInfoReply(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("core_id", ctypes.c_uint32),
        ("fw_version", ctypes.c_uint32),
        ("ccount", ctypes.c_uint32),
        ("jobs_done", ctypes.c_uint32),
        ("sram_base", ctypes.c_uint32),
    ]


class ApuConv2dI8Args(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("in_h", ctypes.c_uint32),
        ("in_w", ctypes.c_uint32),
        ("in_c", ctypes.c_uint32),
        ("out_h", ctypes.c_uint32),
        ("out_w", ctypes.c_uint32),
        ("out_c", ctypes.c_uint32),
        ("kh", ctypes.c_uint32),
        ("kw", ctypes.c_uint32),
        ("stride_h", ctypes.c_uint32),
        ("stride_w", ctypes.c_uint32),
        ("pad_top", ctypes.c_uint32),
        ("pad_left", ctypes.c_uint32),
        ("zp_in", ctypes.c_int32),
        ("zp_filt", ctypes.c_int32),
        ("zp_out", ctypes.c_int32),
        ("mult", ctypes.c_int32),
        ("shift", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("has_bias", ctypes.c_uint32),
    ]


class ApuGemmI8Args(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("m", ctypes.c_uint32),
        ("n", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
        ("zp_a", ctypes.c_int32),
        ("zp_b", ctypes.c_int32),
        ("zp_out", ctypes.c_int32),
        ("mult", ctypes.c_int32),
        ("shift", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("has_bias", ctypes.c_uint32),
    ]


class ApuAvgpoolI8Args(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("in_h", ctypes.c_uint32),
        ("in_w", ctypes.c_uint32),
        ("in_c", ctypes.c_uint32),
        ("out_h", ctypes.c_uint32),
        ("out_w", ctypes.c_uint32),
        ("kh", ctypes.c_uint32),
        ("kw", ctypes.c_uint32),
        ("stride_h", ctypes.c_uint32),
        ("stride_w", ctypes.c_uint32),
        ("pad_top", ctypes.c_uint32),
        ("pad_left", ctypes.c_uint32),
        ("zp_in", ctypes.c_int32),
        ("zp_out", ctypes.c_int32),
        ("mult", ctypes.c_int32),
        ("shift", ctypes.c_int32),
        ("act_min", ctypes.c_int32),
        ("act_max", ctypes.c_int32),
    ]


class ApuShiftConcatI8Args(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("total_rows", ctypes.c_uint32),
        ("new_rows", ctypes.c_uint32),
        ("row_bytes", ctypes.c_uint32),
    ]


class ApuGraphStepUnion(ctypes.Union):
    _pack_ = 1
    _fields_ = [
        ("gemm", ApuGemmI8Args),
        ("conv", ApuConv2dI8Args),
        ("avgpool", ApuAvgpoolI8Args),
        ("shift_concat", ApuShiftConcatI8Args),
    ]


class ApuGraphStep(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("a_bo", ctypes.c_uint8),
        ("b_bo", ctypes.c_uint8),
        ("c_bo", ctypes.c_uint8),
        ("bias_bo", ctypes.c_uint8),
        ("qparams_bo", ctypes.c_uint8),
        ("reserved", ctypes.c_uint16),
        ("a_off", ctypes.c_uint32),
        ("b_off", ctypes.c_uint32),
        ("c_off", ctypes.c_uint32),
        ("bias_off", ctypes.c_uint32),
        ("qparams_off", ctypes.c_uint32),
        ("u", ApuGraphStepUnion),
    ]


_lib.mtk_apu_open.restype = ctypes.c_void_p
_lib.mtk_apu_close.argtypes = [ctypes.c_void_p]
_lib.mtk_apu_is_online.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
_lib.mtk_apu_is_online.restype = ctypes.c_int
_lib.mtk_apu_get_info.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ApuInfoReply)]
_lib.mtk_apu_get_info.restype = ctypes.c_int

_lib.mtk_apu_gemm_i8.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
]
_lib.mtk_apu_gemm_i8.restype = ctypes.c_int

_lib.mtk_apu_gemm_f32.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
]
_lib.mtk_apu_gemm_f32.restype = ctypes.c_int

_lib.mtk_apu_conv2d_i8.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(ApuConv2dI8Args), ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32),
]
_lib.mtk_apu_conv2d_i8.restype = ctypes.c_int

_lib.mtk_apu_bo_alloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_lib.mtk_apu_bo_alloc.restype = ctypes.c_void_p
_lib.mtk_apu_bo_free.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.mtk_apu_bo_write.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_lib.mtk_apu_bo_write.restype = ctypes.c_int
_lib.mtk_apu_bo_read.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_lib.mtk_apu_bo_read.restype = ctypes.c_int

_lib.mtk_apu_gemm_i8_bo.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
]
_lib.mtk_apu_gemm_i8_bo.restype = ctypes.c_int

_lib.mtk_apu_conv2d_i8_bo.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.POINTER(ApuConv2dI8Args), ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32),
]
_lib.mtk_apu_conv2d_i8_bo.restype = ctypes.c_int

_lib.mtk_apu_vec_op_f32.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
]
_lib.mtk_apu_vec_op_f32.restype = ctypes.c_int

_lib.mtk_apu_bo_da.argtypes = [ctypes.c_void_p]
_lib.mtk_apu_bo_da.restype = ctypes.c_uint64

_lib.mtk_apu_exec_graph.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32,
    ctypes.c_void_p, ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32,
    ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
]
_lib.mtk_apu_exec_graph.restype = ctypes.c_int


def _as_c_array(data, typecode):
    """Return a contiguous ctypes-compatible buffer plus C pointer for *data*."""
    ctype_map = {
        "b": ctypes.c_int8,
        "i": ctypes.c_int32,
        "f": ctypes.c_float,
    }
    if _np is not None and isinstance(data, _np.ndarray):
        dtype = {"b": _np.int8, "i": _np.int32, "f": _np.float32}[typecode]
        arr = _np.ascontiguousarray(data, dtype=dtype)
        return arr, arr.ctypes.data
    if isinstance(data, array.array) and data.typecode == typecode:
        buf = data
    else:
        buf = array.array(typecode, data)
    raw = (ctype_map[typecode] * len(buf)).from_buffer(buf)
    return buf, ctypes.addressof(raw)


def _alloc_out(typecode, count, use_numpy):
    ctype_map = {
        "b": ctypes.c_int8,
        "i": ctypes.c_int32,
        "f": ctypes.c_float,
    }
    if use_numpy and _np is not None:
        dtype = {"b": _np.int8, "i": _np.int32, "f": _np.float32}[typecode]
        arr = _np.empty(count, dtype=dtype)
        return arr, arr.ctypes.data
    buf = array.array(typecode, [0]) * count
    raw = (ctype_map[typecode] * count).from_buffer(buf)
    return buf, ctypes.addressof(raw)


class APUBuffer:
    """Persistent IOMMU-mapped DMA buffer for zero-copy weight/activation reuse."""

    def __init__(self, ctx, size: int):
        self._ctx = ctx
        self.size = int(size)
        self._bo = _lib.mtk_apu_bo_alloc(ctx, self.size)
        if not self._bo:
            raise MemoryError(f"Failed to allocate APU BO of {self.size} bytes")

    @property
    def da(self) -> int:
        return int(_lib.mtk_apu_bo_da(self._bo)) if self._bo else 0

    def write(self, data, size: int | None = None) -> None:
        buf = bytes(data) if not isinstance(data, (bytes, bytearray, memoryview)) else data
        n = len(buf) if size is None else int(size)
        cbuf = (ctypes.c_uint8 * n).from_buffer_copy(buf[:n])
        rc = _lib.mtk_apu_bo_write(self._bo, cbuf, n)
        if rc < 0:
            raise OSError(-rc, "mtk_apu_bo_write failed")

    def read(self, size: int | None = None) -> bytes:
        n = self.size if size is None else int(size)
        out = bytearray(n)
        cbuf = (ctypes.c_uint8 * n).from_buffer(out)
        rc = _lib.mtk_apu_bo_read(self._bo, cbuf, n)
        if rc < 0:
            raise OSError(-rc, "mtk_apu_bo_read failed")
        return bytes(out)

    def close(self) -> None:
        if self._bo and self._ctx:
            _lib.mtk_apu_bo_free(self._ctx, self._bo)
            self._bo = None


class MTKAPU:
    def __init__(self):
        self._ctx = _lib.mtk_apu_open()
        if not self._ctx:
            raise OSError("Failed to open drm_apu device (/dev/dri/renderD*)")

    def alloc_bo(self, size: int) -> APUBuffer:
        return APUBuffer(self._ctx, size)

    def close(self):
        if self._ctx:
            _lib.mtk_apu_close(self._ctx)
            self._ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def is_online(self, core=0):
        return _lib.mtk_apu_is_online(self._ctx, core) > 0

    def info(self, core=0):
        rep = ApuInfoReply()
        rc = _lib.mtk_apu_get_info(self._ctx, core, ctypes.byref(rep))
        if rc < 0:
            raise OSError(-rc, "mtk_apu_get_info failed")
        return {
            "magic": hex(rep.magic),
            "core_id": rep.core_id,
            "fw_version": hex(rep.fw_version),
            "ccount": rep.ccount,
            "jobs_done": rep.jobs_done,
            "sram_base": hex(rep.sram_base),
        }

    def gemm_i8(self, a, b, m, n, k, bias=None, zp_a=0, zp_b=0, zp_out=0,
                mult=0x40000000, shift=0, flags=0, core=0):
        """Execute INT8 GEMM on VP6 core and return (output_buffer, cycles)."""
        use_np = _np is not None and isinstance(a, _np.ndarray)
        a_buf, a_ptr = _as_c_array(a, "b")
        b_buf, b_ptr = _as_c_array(b, "b")
        bias_buf, bias_ptr = _as_c_array(bias, "i") if bias is not None else (None, None)
        out_tc = "i" if (flags & APU_GEMM_FLAG_OUT_I32) else "b"
        c_buf, c_ptr = _alloc_out(out_tc, m * n, use_np)
        cyc = ctypes.c_uint32(0)

        rc = _lib.mtk_apu_gemm_i8(
            self._ctx, core, a_ptr, b_ptr, bias_ptr, c_ptr,
            m, n, k, zp_a, zp_b, zp_out, mult, shift, flags, ctypes.byref(cyc)
        )
        if rc < 0:
            raise OSError(-rc, f"mtk_apu_gemm_i8 failed on core {core}")
        if use_np:
            c_buf = c_buf.reshape((m, n))
        return c_buf, cyc.value

    def gemm_f32(self, a, b, m, n, k, bias=None, flags=0, core=0):
        """Execute FP32 GEMM on VP6 core and return (output_buffer, cycles)."""
        use_np = _np is not None and isinstance(a, _np.ndarray)
        a_buf, a_ptr = _as_c_array(a, "f")
        b_buf, b_ptr = _as_c_array(b, "f")
        bias_buf, bias_ptr = _as_c_array(bias, "f") if bias is not None else (None, None)
        c_buf, c_ptr = _alloc_out("f", m * n, use_np)
        cyc = ctypes.c_uint32(0)

        rc = _lib.mtk_apu_gemm_f32(
            self._ctx, core, a_ptr, b_ptr, bias_ptr, c_ptr,
            m, n, k, flags, ctypes.byref(cyc)
        )
        if rc < 0:
            raise OSError(-rc, f"mtk_apu_gemm_f32 failed on core {core}")
        if use_np:
            c_buf = c_buf.reshape((m, n))
        return c_buf, cyc.value

    def conv2d_i8(self, inp, flt, cfg, bias=None, depthwise=False, core=0):
        """Execute INT8 Conv2D / DepthwiseConv2D NHWC on VP6 core and return (output_buffer, cycles)."""
        if not isinstance(cfg, ApuConv2dI8Args):
            cfg = ApuConv2dI8Args(**cfg)
        out_ch = cfg.in_c if depthwise else cfg.out_c
        use_np = _np is not None and isinstance(inp, _np.ndarray)
        in_buf, in_ptr = _as_c_array(inp, "b")
        flt_buf, flt_ptr = _as_c_array(flt, "b")
        bias_buf, bias_ptr = _as_c_array(bias, "i") if bias is not None else (None, None)
        out_buf, out_ptr = _alloc_out("b", cfg.out_h * cfg.out_w * out_ch, use_np)
        cyc = ctypes.c_uint32(0)

        rc = _lib.mtk_apu_conv2d_i8(
            self._ctx, core, in_ptr, flt_ptr, bias_ptr, out_ptr,
            ctypes.byref(cfg), 1 if depthwise else 0, ctypes.byref(cyc)
        )
        if rc < 0:
            raise OSError(-rc, f"mtk_apu_conv2d_i8 failed on core {core}")
        if use_np:
            out_buf = out_buf.reshape((cfg.out_h, cfg.out_w, out_ch))
        return out_buf, cyc.value

    def gemm_i8_bo(self, bo_a, bo_b, bo_c, m, n, k, bo_bias=None, bo_qparams=None,
                   zp_a=0, zp_b=0, zp_out=0, mult_or_min=0x40000000, shift_or_max=0,
                   flags=0, core=0):
        """Execute INT8 GEMM on persistent APUBuffers and return cycles."""
        cyc = ctypes.c_uint32(0)
        rc = _lib.mtk_apu_gemm_i8_bo(
            self._ctx, core, bo_a._bo, bo_b._bo,
            bo_bias._bo if bo_bias is not None else None,
            bo_qparams._bo if bo_qparams is not None else None,
            bo_c._bo, m, n, k, zp_a, zp_b, zp_out,
            mult_or_min, shift_or_max, flags, ctypes.byref(cyc)
        )
        if rc < 0:
            raise OSError(-rc, f"mtk_apu_gemm_i8_bo failed on core {core}")
        return cyc.value

    def conv2d_i8_bo(self, bo_in, bo_flt, bo_out, cfg, bo_bias=None, bo_qparams=None,
                     depthwise=False, core=0):
        """Execute INT8 Conv2D/DWConv2D on persistent APUBuffers and return cycles."""
        if not isinstance(cfg, ApuConv2dI8Args):
            cfg = ApuConv2dI8Args(**cfg)
        cyc = ctypes.c_uint32(0)
        rc = _lib.mtk_apu_conv2d_i8_bo(
            self._ctx, core, bo_in._bo, bo_flt._bo,
            bo_bias._bo if bo_bias is not None else None,
            bo_qparams._bo if bo_qparams is not None else None,
            bo_out._bo, ctypes.byref(cfg), 1 if depthwise else 0, ctypes.byref(cyc)
        )
        if rc < 0:
            raise OSError(-rc, f"mtk_apu_conv2d_i8_bo failed on core {core}")
        return cyc.value

    def vec_op_f32(self, op, a, b=None, core=0):
        """Execute FP32 vector operation on VP6 core and return (output_buffer, cycles)."""
        use_np = _np is not None and isinstance(a, _np.ndarray)
        a_buf, a_ptr = _as_c_array(a, "f")
        n = len(a_buf)
        b_buf, b_ptr = _as_c_array(b, "f") if b is not None else (None, None)
        c_buf, c_ptr = _alloc_out("f", n, use_np)
        cyc = ctypes.c_uint32(0)

        rc = _lib.mtk_apu_vec_op_f32(
            self._ctx, core, op, a_ptr, b_ptr, c_ptr, n, ctypes.byref(cyc)
        )
        if rc < 0:
            raise OSError(-rc, f"mtk_apu_vec_op_f32 failed on core {core}")
        return c_buf, cyc.value

    def exec_graph(self, bo_steps, num_steps, data_bos, flags=0, core=0, timeout_ms=20000):
        """Execute a precompiled step list on VP6 in a single RPMsg round-trip."""
        arr_t = ctypes.c_void_p * len(data_bos)
        bo_arr = arr_t(*(bo._bo for bo in data_bos))
        cyc = ctypes.c_uint32(0)
        rc = _lib.mtk_apu_exec_graph(
            self._ctx, core, bo_steps._bo, num_steps,
            bo_arr, len(data_bos), flags, ctypes.byref(cyc), timeout_ms,
        )
        if rc < 0:
            raise OSError(-rc, f"mtk_apu_exec_graph failed on core {core}")
        return cyc.value

    @staticmethod
    def run_dual_core(tasks):
        """Dispatch callables (or (core_id, fn)) concurrently across VP6 cores 0 and 1."""
        results = [None] * len(tasks)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = []
            for idx, item in enumerate(tasks):
                if callable(item):
                    core_id = idx & 1
                    futs.append((idx, pool.submit(item, core_id)))
                else:
                    core_id, fn = item
                    futs.append((idx, pool.submit(fn, core_id)))
            for idx, fut in futs:
                results[idx] = fut.result()
        return results
