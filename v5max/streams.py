"""Bounded native NVMe transfers for the two FP8 banks."""

from pathlib import Path
import ctypes as C


class Streams:
    def __init__(self, tier):
        self.tier = tier
        self.jobs = (C.c_uint64 * 80)()
        from .layout import BIN
        lib = C.CDLL(str(BIN / "stream4.dll"))
        self.lib = lib
        lib.stream_open.argtypes = [C.c_wchar_p]
        lib.stream_open.restype = C.c_void_p
        lib.stream_begin.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
        lib.stream_end.argtypes = [C.c_void_p]
        lib.stream_close.argtypes = [C.c_void_p]
        lib.stream_close.restype = None
        self.handle = lib.stream_open(str(tier.path))
        if not self.handle:
            raise OSError("Opening the read-only model streams failed")

    def launch(self, jobs, target):
        d = self.tier
        a = self.jobs
        for k, (layer, e, i, addr, hit) in enumerate(jobs):
            j = 10 * k
            if (
                not 0 <= i < 8
                or not 0 <= e < 256
                or not d.base <= addr <= d.pool.data_ptr() + d.pool.nbytes - d.stride
            ):
                raise ValueError("Invalid expert location")
            (s0, b0), (s1, b1) = d.scale_ptrs[layer]
            assert b0 == 512 and b1 == 256
            o0, o1 = d.file_offsets[layer]
            a[j : j + 10] = (
                target[0] + i * 2097152,
                target[1] + i * 512,
                target[2] + i * 1048576,
                target[3] + i * 256,
                o0 + e * d.stride,
                o1 + e * d.stride,
                s0 + e * 512,
                s1 + e * 256,
                addr,
                int(hit),
            )
        err = self.lib.stream_begin(self.handle, a, len(jobs))
        if err:
            raise C.WinError(err)
        return [self]

    def result(self):
        err = self.lib.stream_end(self.handle)
        if err:
            raise C.WinError(err)

    def close(self):
        if self.handle:
            self.lib.stream_close(self.handle)
            self.handle = None
