"""Windows slows down programs without a window to save power. Measured on an i7-12700H laptop,
that made finding the hand take 46 ms instead of 8. The helper processes ask not to be slowed."""
import sys


def full_speed():
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    off = PowerThrottling(1, 1, 0)  # version 1, control execution speed, state: not throttled
    kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(off), ctypes.sizeof(off))
