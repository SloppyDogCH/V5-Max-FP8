"""Serialize local benchmark and generation processes before importing CUDA."""

import ctypes as c


def acquire():
    k = c.WinDLL("kernel32", use_last_error=True)
    create = k.CreateMutexW
    create.argtypes = [c.c_void_p, c.c_int, c.c_wchar_p]
    create.restype = c.c_void_p
    wait = k.WaitForSingleObject
    wait.argtypes = [c.c_void_p, c.c_uint32]
    wait.restype = c.c_uint32
    handle = create(None, False, r"Local\V5Max-Alpha-FP8")
    if not handle:
        raise c.WinError(c.get_last_error())
    status = wait(handle, 0)
    if status == 258:
        print("Another Alpha job is running. Waiting for it to finish.", flush=True)
        status = wait(handle, 0xFFFFFFFF)
    if status not in (0, 128):
        raise c.WinError(c.get_last_error())
    # The handle is owned until process teardown, including CUDA cleanup.
    return handle
