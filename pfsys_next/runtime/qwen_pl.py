"""Reserved DDR and MMIO for the Zynq-7020 prefill projection."""
import ctypes
import fcntl
import mmap
import os
import re
import struct
import threading
import time
from pathlib import Path
from qwen_paths import BITSTREAM_DIR

import numpy as np


def _dt_property(path):
    with path.open("rb") as f:
        return f.read()


class PrefillPL:
    XQ, SCALES, INPUT_SLOT_BYTES, WEIGHTS = 0, 0x70000, 0x74000, 0x400000
    OUT = 2 * INPUT_SLOT_BYTES
    OUT_SLOT_BYTES = 0x180000
    OUT_BANK_BYTES = 0x80000
    Q8_HEAD_BYTES = 65536 * 1024 + 6144 * (1024 // 64)
    COUNTERS = ('hp0_requests', 'hp0_bytes', 'hp2_requests', 'hp2_bytes',
                'compute_cycles', 'read_compute_cycles')

    def __init__(self, kernels, projections, groups=()):
        dt = Path('/proc/device-tree')
        dev = dt / 'qwen-prefill'
        compatible = _dt_property(dev / 'compatible').split(b'\0')
        family = [s for s in compatible if s in (b'qwen,pf2hp', b'qwen,pfover', b'qwen,pfphase3', b'qwen,pfdecode')]
        if len(family) != 1:
            raise RuntimeError('Invalid Qwen prefill device-tree binding')
        ids = {b'qwen,pfover': 0x50463232, b'qwen,pfphase3': 0x50463330,
               b'qwen,pfdecode': 0x50464447}
        self.instrumented = family[0] in ids
        self.token_major = family[0] == b'qwen,pfphase3'
        self.single_token_only = family[0] == b'qwen,pfdecode'
        self._mode = self.single_token_only
        self._payloads = None
        self._inflight = False
        self._inflight_slot = None
        hybrid = os.environ.get('QWEN_PL_HYBRID') == '1'
        self.burst_ffn = os.environ.get('QWEN_PL_FFN_BURST') == '1'
        self.fused_decode = self.burst_ffn or os.environ.get('QWEN_PL_FFN_NEXT') == '1'
        self.extended_decode = self.fused_decode or os.environ.get('QWEN_PL_DECODE_NEXT') == '1'
        self.verify8 = os.environ.get('QWEN_PL_VERIFY8') == '1'
        prefill_next = os.environ.get('QWEN_PL_PREFILL_NEXT', '0')
        if (self.extended_decode or prefill_next in ('1', 'paired') or self.verify8) and not hybrid:
            raise RuntimeError('Experimental PL images require hybrid mode')
        if hybrid:
            if family[0] not in (b'qwen,pfphase3', b'qwen,pfdecode'):
                raise RuntimeError('Hybrid projection requires the phase3 DMA binding')
            from program_pl import check_test_boot, read_payload
            check_test_boot()
        if struct.unpack('>II', _dt_property(dev / 'reg')) != (0x43C20000, 0x20000):
            raise RuntimeError('Unexpected Qwen PL register range')
        if (dev / 'qwen,dma-window').exists():
            self.base, size = struct.unpack('>II', _dt_property(dev / 'qwen,dma-window'))
            with open('/proc/iomem') as iomem:
                ranges = [tuple(int(v, 16) for v in matched.groups()) for line in iomem
                          for matched in [re.match(r'^([0-9a-f]+)-([0-9a-f]+) : System RAM$', line.strip())]
                          if matched]
            if not ranges or any(start < self.base + size and stop >= self.base
                                 for start, stop in ranges):
                raise RuntimeError('The temporary DMA window overlaps Linux System RAM')
        else:
            pools = list((dt / 'reserved-memory').glob('qwen-prefill-dma@*'))
            if len(pools) != 1 or not (pools[0] / 'no-map').exists():
                raise RuntimeError('Qwen prefill requires one no-map DMA region')
            if _dt_property(dev / 'memory-region') != _dt_property(pools[0] / 'phandle'):
                raise RuntimeError('The Qwen device and DMA pool have different phandles')
            self.base, size = struct.unpack('>II', _dt_property(pools[0] / 'reg'))
        if self.base % mmap.PAGESIZE or size % mmap.PAGESIZE or self.base + size > 0x40000000:
            raise RuntimeError('DMA region is outside the AX7020 DDR address window')
        self._layout = {}
        self._groups = {}
        end = self.WEIGHTS
        for group in groups:
            pieces = tuple(p[:4] for p in group)
            if any(piece in self._layout for piece in pieces):
                continue
            width = pieces[0][3]
            rows = sum(p[2] for p in pieces)
            extended = self.extended_decode and 6144 < rows <= 8192
            if not (self.supports(rows, width) or extended) or any(
                    not self.supports(p[2], p[3]) or p[3] != width or
                    (p[2] * (width // 64)) % 16 for p in pieces):
                continue
            weight = end
            exponent = weight + rows * width
            for piece in pieces:
                self._layout[piece] = weight, exponent
                weight += piece[2] * width
                exponent += piece[2] * (width // 64)
            self._groups[pieces] = rows, (end, end + rows * width)
            end = (exponent + 63) & ~63
        for mant, exps, rows, width, *_ in projections:
            key = (mant, exps, rows, width)
            if key in self._layout or not self.supports(rows, width):
                continue
            exponent = end + rows * width
            self._layout[key] = end, exponent
            end = (exponent + rows * (width // 64) + 63) & ~63
        if end > size:
            raise RuntimeError('Reserved DMA region cannot hold the prefill weights')
        self._weight_end, self._arena_size = end, size
        self._pack = kernels.qwen_pl_pack
        self._pack.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2
        self._pack.restype = None
        self.pack_ffn = getattr(kernels, 'qwen_pl_pack_ffn', None)
        if self.pack_ffn is not None:
            self.pack_ffn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
            self.pack_ffn.restype = None
        self._begin = kernels.qwen_pl_begin
        self._begin.argtypes = [ctypes.c_void_p] + [ctypes.c_uint32] * 5 + [ctypes.c_int] * 3
        self._begin.restype = ctypes.c_int
        self._wait = kernels.qwen_pl_wait
        self._wait.argtypes = [ctypes.c_void_p]
        self._wait.restype = ctypes.c_int
        self._owner = threading.get_ident()
        self._wait_background = (getattr(kernels, 'qwen_pl_wait_background', None)
                                 if os.environ.get('QWEN_PL_BACKGROUND_WAIT') == '1' else None)
        if self._wait_background is not None:
            self._wait_background.argtypes = [ctypes.c_void_p]
            self._wait_background.restype = ctypes.c_int
        self._read_result = getattr(kernels, 'qwen_pl_copy_out', None)
        if self._read_result is None:
            self._read_result = ctypes.memmove
        else:
            self._read_result.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t]
            self._read_result.restype = None
        self._lock = open('/run/lock/qwen-prefill.lock', 'a')
        fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fd = os.open('/dev/mem', os.O_RDWR | os.O_SYNC)
        self.failed = False
        try:
            if hybrid:
                self._clocks = mmap.mmap(fd, 0x1000, access=mmap.ACCESS_READ, offset=0xF8000000)
                self._hybrid_core = self._check_hybrid_clocks()
                files = ('prefill125_existing.bit', 'decode125.bit') if self._hybrid_core == 125 else (
                    'pfphase3_100.bit', 'pfdecode.bit')
                prefill_signature = ids[b'qwen,pfphase3']
                decode_signature = ids[b'qwen,pfdecode']
                if (self.extended_decode or prefill_next in ('1', 'paired') or self.verify8) and self._hybrid_core != 125:
                    raise RuntimeError('Experimental PL images require the verified 125 MHz clock')
                if self._hybrid_core == 125 and prefill_next in ('1', 'auto'):
                    files = ('prefill_fifo125.bit', files[1])
                    prefill_signature = 0x50463350
                if prefill_next == 'paired':
                    files = ('prefill8_paired125.bit', files[1])
                    prefill_signature = 0x50463850
                if self.burst_ffn:
                    files = (files[0], 'decode_ffn_burst125.bit')
                    decode_signature = 0x50464255
                elif self.fused_decode:
                    files = (files[0], 'decode_ffn125.bit')
                    decode_signature = 0x5046464e
                elif self.extended_decode:
                    files = (files[0], 'decode_group125.bit')
                    decode_signature = 0x50464450
                here = Path(BITSTREAM_DIR)
                self._payloads = {
                    False: (prefill_signature, read_payload(here / files[0])),
                    True: (decode_signature, read_payload(here / files[1])),
                }
                if self._hybrid_core == 125 and prefill_next == 'auto':
                    paired = here / 'prefill8_paired125.bit'
                    if paired.is_file():
                        self._payloads['paired'] = (0x50463850, read_payload(paired))
                if self.verify8:
                    self._payloads['verify'] = (0x50465238, read_payload(here / 'verify8_125.bit'))
                if os.environ.get('QWEN_PL_PROFILE') == '1':
                    print('[PL clocks] core_mhz={} hp_mhz=166.667'.format(self._hybrid_core), flush=True)
            self.csr = mmap.mmap(fd, 0x1000, offset=0x43C20000)
            if self.instrumented:
                self.perf = mmap.mmap(fd, 0x1000, offset=0x43C30000)
                observed = struct.unpack_from('<I', self.perf)[0]
                if self._payloads is not None:
                    modes = {signature: mode for mode, (signature, _) in self._payloads.items()}
                    if observed not in modes and self._hybrid_core == 125 and (
                            observed in (ids[b'qwen,pfphase3'], 0x50463350, 0x50463850, 0x50465238, 0x50464255)):
                        self._reconfigure(False)
                        observed = self._payloads[False][0]
                    if observed not in modes:
                        raise RuntimeError('Unrecognized live hybrid PL image')
                    self._mode = modes[observed]
                    self.single_token_only = self._mode is True
                    self.token_major = not self.single_token_only
                elif observed != ids[family[0]]:
                    raise RuntimeError('The PL performance signature does not match the device tree')
            if not struct.unpack_from('<I', self.csr)[0] & 4:
                raise RuntimeError('The PL projection is busy')
            self.arena = mmap.mmap(fd, size, offset=self.base)
        finally:
            os.close(fd)
        self._pack_xq = np.empty((2, 64, 3584), dtype=np.int16)
        self._pack_scales = np.empty((2, 64, 3584 // 64), dtype=np.float32)
        self._result_scratch = None if self.token_major else np.empty(
            self.OUT_SLOT_BYTES // 4, dtype=np.float32)
        self._mem = ctypes.addressof(ctypes.c_char.from_buffer(self.arena))
        self._io_mem, self._io_base = self._mem, self.base
        self._io_sysfs = None
        device = os.environ.get('QWEN_PL_UDMABUF')
        if device:
            if not re.fullmatch(r'udmabuf[0-9]+', device):
                raise ValueError('Expected the name of a dedicated u-dma-buf device')
            directory = Path('/sys/class/u-dma-buf') / device
            with (directory / 'size').open() as f:
                length = int(f.read(), 0)
            with (directory / 'phys_addr').open() as f:
                address = int(f.read(), 0)
            with (directory / 'sync_mode').open() as f:
                mode = int(f.read(), 0)
            with (directory / 'dma_coherent').open() as f:
                coherent = int(f.read(), 0)
            used = self.OUT + 2 * self.OUT_SLOT_BYTES
            if coherent != 0 or mode not in (0, 1, 2, 3) or length < used or address % mmap.PAGESIZE or (
                    not 0 < address or address + length > self.base):
                raise RuntimeError('HP DMA requires a noncoherent device with enough low DDR space')
            for attribute in ('sync_for_cpu', 'sync_for_device'):
                fd = os.open(str(directory / attribute), os.O_WRONLY)
                os.close(fd)
            fd = os.open('/dev/' + device, os.O_RDWR)
            try:
                self._io_map = mmap.mmap(fd, used)
            finally:
                os.close(fd)
            self._io_mem = ctypes.addressof(ctypes.c_char.from_buffer(self._io_map))
            self._io_base = address
            self._io_sysfs = directory
        self._csr = ctypes.addressof(ctypes.c_char.from_buffer(self.csr))
        stage_started = time.monotonic()
        for (mant, exps, rows, width), (weight, exponent) in self._layout.items():
            mantissa_bytes = rows * width
            ctypes.memmove(self._mem + weight, mant, mantissa_bytes)
            ctypes.memmove(self._mem + exponent, exps, mantissa_bytes // 64)
        self.weight_setup_seconds = time.monotonic() - stage_started
        self.pack_seconds = self.output_seconds = 0.0
        self.output_bytes = 0
        self.launches = 0
        self.pack_overlap_cycles = 0
        self.totals = [0] * len(self.COUNTERS)
        self.run_seconds = 0.0

    def _check_hybrid_clocks(self):
        io_pll, = struct.unpack_from('<I', self._clocks, 0x108)
        lock, = struct.unpack_from('<I', self._clocks, 0x10c)
        fclk0, = struct.unpack_from('<I', self._clocks, 0x170)
        fclk1, = struct.unpack_from('<I', self._clocks, 0x180)
        mask = 0x03f03f30
        core = {0x00100a00: 100, 0x00100800: 125}.get(fclk0 & mask)
        if ((io_pll >> 12) & 127 != 30 or io_pll & 0x11 or not lock & 4 or
                core is None or fclk1 & mask != 0x00100600):
            raise RuntimeError('Hybrid mode requires a locked IO PLL and validated PL clocks')
        return core

    def switch_mode(self, mode, tokens=0):
        if mode is False and 17 <= tokens <= 24 and self._payloads and 'paired' in self._payloads:
            mode = 'paired'
        if self._payloads is None or self._mode == mode:
            return
        self._reconfigure(mode)

    def _reconfigure(self, mode):
        if self.failed or self._inflight or not struct.unpack_from('<I', self.csr)[0] & 4:
            raise RuntimeError('Cannot switch PL images while projection work is outstanding')
        from program_pl import load_payload
        expected, data = self._payloads[mode]
        if self._check_hybrid_clocks() != self._hybrid_core:
            raise RuntimeError('The PL core clock changed during the session')
        started = time.monotonic()
        self.failed = True
        load_payload(data)
        if self._check_hybrid_clocks() != self._hybrid_core:
            raise RuntimeError('The PL core clock changed during the session')
        if struct.unpack_from('<I', self.perf)[0] != expected:
            raise RuntimeError('Unexpected PL signature after reconfiguration')
        if not struct.unpack_from('<I', self.csr)[0] & 4:
            raise RuntimeError('The reconfigured PL projection is not idle')
        self._mode = mode
        self.single_token_only = mode is True
        self.token_major = not self.single_token_only
        self.failed = False
        if os.environ.get('QWEN_PL_PROFILE') == '1':
            print('[PL switch] {} ms={:.1f}'.format(
                {False: 'prefill', True: 'decode', 'verify': 'verify', 'paired': 'prefill paired'}[mode],
                1000 * (time.monotonic() - started)), flush=True)

    @staticmethod
    def supports(rows, width):
        return 0 < rows <= 6144 and 64 <= width <= 3584 and width % 64 == 0

    def supports_tokens(self, count):
        return 1 <= count <= (1 if self.single_token_only else 8 if self._mode == 'verify' else 64)

    def _sync_io(self, offset, length, for_cpu, direction):
        # The two slots start on separate cache lines. Align the end outward.
        size = (length + 31) & ~31
        if offset % 32 or size < 32 or offset + size > self.OUT + 2 * self.OUT_SLOT_BYTES:
            raise ValueError('Invalid DMA synchronization range')
        value = '0x{:08x}{:08x}'.format(offset, size | (direction << 2) | 1)
        attribute = 'sync_for_cpu' if for_cpu else 'sync_for_device'
        with (self._io_sysfs / attribute).open('w') as f:
            f.write(value)

    def compute_counter(self):
        return struct.unpack_from('<I', self.perf, 0x14)[0]

    def stage(self, x, input_slot=0, ffn_up=None):
        if self.failed:
            raise RuntimeError('The PL projection timed out and requires reset')
        if input_slot not in (0, 1) or input_slot == self._inflight_slot:
            raise RuntimeError('Input DMA slot is unavailable')
        tokens, width = x.shape
        if not (self.supports_tokens(tokens) and self.supports(1, width) and
                x.shape == (tokens, width) and x.dtype == np.float32 and x.flags.c_contiguous):
            raise ValueError('Invalid prefill activation')
        began = time.monotonic()
        overlap = self.compute_counter() if self.instrumented and self._inflight else None
        xq = self._pack_xq[input_slot].ctypes.data
        scales = self._pack_scales[input_slot].ctypes.data
        offset = input_slot * self.INPUT_SLOT_BYTES
        if ffn_up is None:
            self._pack(x.ctypes.data, xq, scales, tokens, width)
        else:
            if (self.pack_ffn is None or ffn_up.shape != x.shape or
                    ffn_up.dtype != np.float32 or not ffn_up.flags.c_contiguous):
                raise ValueError('Invalid FFN activation')
            self.pack_ffn(x.ctypes.data, ffn_up.ctypes.data, xq, scales, tokens, width)
        self._upload_activation(xq, scales, tokens, width, offset)
        self.pack_seconds += time.monotonic() - began
        if overlap is not None:
            self.pack_overlap_cycles += (self.compute_counter() - overlap) & 0xffffffff

    def _upload_activation(self, xq, scales, tokens, width, offset):
        # Write the uncached DMA aperture in contiguous runs.
        ctypes.memmove(self._io_mem + offset + self.XQ, xq, tokens * width * 2)
        scale_bytes = tokens * (width // 64) * 4
        ctypes.memmove(self._io_mem + offset + self.SCALES, scales, scale_bytes)
        if self._io_sysfs:
            self._sync_io(offset + self.XQ, tokens * width * 2, False, 1)
            self._sync_io(offset + self.SCALES, scale_bytes, False, 1)

    def head_q8_fits(self):
        return self._payloads is not None and self._weight_end + self.Q8_HEAD_BYTES <= self._arena_size

    def install_head_q8(self, head):
        rows, width, max_rows = 65536, 1024, 6144
        if not self._payloads or self._inflight or head.nbytes != rows * (width + 4):
            raise RuntimeError('Q8 output head requires an idle hybrid DMA runtime')
        weight = self._weight_end
        exponent = weight + rows * width
        exponent_size = max_rows * width // 64
        end = exponent + exponent_size
        if end > self._arena_size:
            raise RuntimeError('Q8 output head needs {} more bytes in the reserved DMA window'.format(
                end - self._arena_size))
        ctypes.memmove(self._mem + weight, head.ctypes.data, rows * width)
        ctypes.memset(self._mem + exponent, 134, exponent_size)
        self._weight_end = end
        self._head_q8_weight = weight
        self._head_q8_exponent = exponent
        self._head_q8_unit_scale = np.ones(width // 64, dtype=np.float32)

    def head_q8_dots(self, xq, out):
        if self._inflight or xq.shape != (1024,) or xq.dtype != np.int16 or (
                out.shape != (65536,) or out.dtype != np.float32 or
                not xq.flags.c_contiguous or not out.flags.c_contiguous):
            raise ValueError('Invalid Q8 output head projection')
        self.switch_mode(True)
        self._upload_activation(xq.ctypes.data, self._head_q8_unit_scale.ctypes.data, 1, 1024, 0)
        for first in range(0, len(out), 6144):
            block = out[first:first + 6144].reshape(1, -1)
            self._start(block.size, 1, 1024, 0,
                        (self._head_q8_weight + first * 1024, self._head_q8_exponent), 0)
            self._complete()
            self._copy_output(block, 0)

    def stage_ffn_rows(self, gate, up, column, width, input_slot):
        tokens, columns = gate.shape
        if (input_slot not in (0, 1) or input_slot == self._inflight_slot or
                self.pack_ffn is None or gate.dtype != np.float32 or up.dtype != np.float32 or
                not gate.flags.c_contiguous or not up.flags.c_contiguous or up.shape != gate.shape or
                not self.supports_tokens(tokens) or not self.supports(1, width) or
                columns <= 0 or columns % 64 or column < 0 or column % 64 or column + columns > width):
            raise ValueError('Invalid FFN packing slice')
        began = time.monotonic()
        # A queued projection can start after the host has entered this function.
        overlap = self.compute_counter() if self.instrumented else None
        xq = self._pack_xq[input_slot].ctypes.data
        exps = self._pack_scales[input_slot].ctypes.data
        self.pack_ffn(gate.ctypes.data, up.ctypes.data, xq, exps, tokens, columns)
        offset = input_slot * self.INPUT_SLOT_BYTES
        dst_x = self._io_mem + offset + self.XQ + 2 * column
        dst_s = self._io_mem + offset + self.SCALES + 4 * (column // 64)
        for t in range(tokens):
            ctypes.memmove(dst_x + 2 * t * width, xq + 2 * t * columns, 2 * columns)
            ctypes.memmove(dst_s + 4 * t * (width // 64), exps + 4 * t * (columns // 64),
                           4 * (columns // 64))
        if self._io_sysfs and column + columns == width:
            self._sync_io(offset + self.XQ, tokens * width * 2, False, 1)
            self._sync_io(offset + self.SCALES, tokens * (width // 64) * 4, False, 1)
        self.pack_seconds += time.monotonic() - began
        if overlap is not None:
            self.pack_overlap_cycles += (self.compute_counter() - overlap) & 0xffffffff

    def _start(self, rows, tokens, width, slot, offsets, input_slot, ffn_down=None, bank_offset=0):
        if self.failed or self._inflight or input_slot not in (0, 1):
            raise RuntimeError('The PL is unavailable')
        weight, exponent = offsets
        if self.instrumented:
            self._counter_start = struct.unpack_from('<6I', self.perf, 4)
            self._started_at = time.monotonic()
        out_offset = self.OUT + slot * self.OUT_SLOT_BYTES + bank_offset
        out_count = rows * tokens if ffn_down is None else 1024
        if self._io_sysfs:
            self._sync_io(out_offset, out_count * 4, False, 2)
        if ffn_down is not None:
            down_weight, down_exponents = ffn_down
            # These are the extra AXI-Lite registers in the fused Decode ABI.
            if self.burst_ffn:
                anchor = min(weight, down_weight)
                gate_bytes, down_bytes = rows * width, 1024 * 3584
                ranges = ((weight, gate_bytes), (down_weight, down_bytes),
                          (exponent, gate_bytes // 64), (down_exponents, down_bytes // 64))
                if any(start & 15 or not self.WEIGHTS <= start <= self._arena_size - size
                       for start, size in ranges):
                    raise ValueError('Unaligned fused weights or range outside the DMA window')
                struct.pack_into('<Q', self.csr, 0x78, (weight - anchor) // 16)
                struct.pack_into('<Q', self.csr, 0x84, (down_weight - anchor) // 16)
                weight = anchor
            else:
                struct.pack_into('<II', self.csr, 0x78, self.base + down_weight, 0)
                struct.pack_into('<II', self.csr, 0x84, self.base + down_weight, 0)
            struct.pack_into('<II', self.csr, 0x90, self.base + down_exponents, 0)
            tokens = 2
        self._inflight = True
        self._inflight_slot = input_slot
        source = self._io_base + input_slot * self.INPUT_SLOT_BYTES
        code = self._begin(self._csr, source + self.XQ, source + self.SCALES,
                           self.base + weight, self.base + exponent, self._io_base + out_offset, tokens, rows, width)
        if code:
            self.failed = True
            raise RuntimeError('PL projection launch failed ({})'.format(code))
        self.launches += 1

    def _complete(self):
        wait = self._wait
        if self._wait_background is not None and threading.get_ident() != self._owner:
            wait = self._wait_background
        code = wait(self._csr)
        if code:
            self.failed = True
            raise RuntimeError('PL projection failed ({})'.format(code))
        self._inflight = False
        self._inflight_slot = None
        if self.instrumented:
            self.run_seconds += time.monotonic() - self._started_at
            end = struct.unpack_from('<6I', self.perf, 4)
            self.totals = [total + ((hi - lo) & 0xffffffff)
                           for total, lo, hi in zip(self.totals, self._counter_start, end)]

    def _copy_output(self, y, slot):
        began = time.monotonic()
        offset = self.OUT + slot * self.OUT_SLOT_BYTES
        if self._io_sysfs:
            self._sync_io(offset, y.nbytes, True, 2)
        source = self._io_mem + offset
        if self.token_major or y.shape[0] == 1:
            self._read_result(y.ctypes.data, source, y.nbytes)
        else:
            scratch = self._result_scratch[:y.size].reshape(y.shape[::-1])
            self._read_result(scratch.ctypes.data, source, y.nbytes)
            y[:] = scratch.T
        self.output_bytes += y.nbytes
        self.output_seconds += time.monotonic() - began

    def project_staged(self, projection, y, tokens, width, input_slot=0):
        if y.shape != (tokens, projection[2]):
            raise ValueError('Output does not match the projection shape')
        if projection[3] != width:
            raise ValueError('Activation width does not match projection')
        self._start(projection[2], tokens, width, 0, self._layout[projection[:4]], input_slot)
        self._complete()
        self._copy_output(y, 0)
        return y

    def project_ffn(self, gate, up, down, x):
        if not self.fused_decode or not self.single_token_only or x.shape != (1, 1024):
            raise ValueError('Fused FFN requires the single-token Decode image')
        rows, offsets = self._groups[gate[:4], up[:4]]
        if rows != 7168 or down[2:4] != (1024, 3584):
            raise ValueError('Unexpected fused FFN dimensions')
        self.stage(x)
        y = np.empty((1, 1024), dtype=np.float32)
        self._start(rows, 1, 1024, 0, offsets, 0, self._layout[down[:4]])
        self._complete()
        self._copy_output(y, 0)
        return y

    def project_group(self, projections, x, input_slot=0):
        self.stage(x, input_slot)
        tokens, width = x.shape
        keys = tuple(p[:4] for p in projections)
        if any(key[3] != width for key in keys):
            raise ValueError('Group activation width does not match its projections')
        merged = self._groups.get(keys)
        if merged is not None and (merged[0] <= 6144 or self.single_token_only):
            rows, offsets = merged
            result = np.empty((tokens, rows), dtype=np.float32)
            self._start(rows, tokens, width, 0, offsets, input_slot)
            self._complete()
            self._copy_output(result, 0)
            cuts = np.cumsum([key[2] for key in keys[:-1]])
            return tuple(np.ascontiguousarray(part) for part in np.split(result, cuts, axis=1))
        jobs = tuple((key[2], self._layout[key]) for key in keys)
        return self._project_sequence(jobs, tokens, width, input_slot)

    def project_rows_group(self, projections, first_row, rows, tokens, input_slot=0, bank=None):
        keys = tuple(p[:4] for p in projections)
        width = keys[0][3]
        if (first_row < 0 or (first_row * (width // 64)) % 16 or
                not self.supports(rows, width) or any(
                    key[3] != width or first_row + rows > key[2] for key in keys)):
            raise ValueError('Invalid projection row range')
        jobs = tuple((rows, (self._layout[key][0] + first_row * width,
                             self._layout[key][1] + first_row * (width // 64))) for key in keys)
        if bank is None:
            return self._project_sequence(jobs, tokens, width, input_slot)
        if not self.token_major or bank not in (0, 1) or len(jobs) > 2 or (
                tokens * rows * 4 > self.OUT_BANK_BYTES):
            raise ValueError('Output tile exceeds its DMA bank')
        views = []
        for slot, (count, offsets) in enumerate(jobs):
            delta = bank * self.OUT_BANK_BYTES
            self._start(count, tokens, width, slot, offsets, input_slot, bank_offset=delta)
            self._complete()
            offset = self.OUT + slot * self.OUT_SLOT_BYTES + delta
            if self._io_sysfs:
                self._sync_io(offset, tokens * count * 4, True, 2)
            mapping = self._io_map if self._io_sysfs else self.arena
            view = np.frombuffer(mapping, dtype=np.float32, count=tokens * count,
                                 offset=offset).reshape(tokens, count)
            view.flags.writeable = False
            views.append(view)
        return tuple(views)

    def _project_sequence(self, jobs, tokens, width, input_slot):
        outputs = tuple(np.empty((tokens, rows), dtype=np.float32) for rows, _ in jobs)
        rows, offsets = jobs[0]
        self._start(rows, tokens, width, 0, offsets, input_slot)
        for i, output in enumerate(outputs):
            self._complete()
            pending = i + 1 < len(outputs)
            if pending:
                rows, offsets = jobs[i + 1]
                self._start(rows, tokens, width, (i + 1) & 1, offsets, input_slot)
            try:
                self._copy_output(output, i & 1)
            except BaseException:
                if pending:
                    self._complete()
                raise
        return outputs
