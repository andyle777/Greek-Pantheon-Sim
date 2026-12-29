"""CUDA and NVML on the MIG devices run_mig.sh made: two 3g.40gb on GPU 0 of
two A100s. Each CUDA case is a process of its own, as CUDA_VISIBLE_DEVICES is
read once."""
import ctypes as C
import os
import subprocess
import sys

build = sys.argv[1]


def nvml():
    lib = C.CDLL(build + "/shim/libnvidia-ml.so.1")
    assert lib.nvmlInit_v2() == 0
    return lib


def handle(lib, index):
    h = C.c_void_p()
    assert lib.nvmlDeviceGetHandleByIndex_v2(index, C.byref(h)) == 0
    return h


def text(fn, h):
    buf = C.create_string_buffer(96)
    assert fn(h, buf, 96) == 0
    return buf.value.decode()


class Memory(C.Structure):
    _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]


def mig_devices(lib, gpu):
    out = []
    for i in range(7):
        m = C.c_void_p()
        if lib.nvmlDeviceGetMigDeviceHandleByIndex(gpu, i, C.byref(m)) == 0:
            out.append(m)
    return out


def cuda_child():
    """Prints what CUDA shows, then holds 1 GiB while NVML is asked about it."""
    cuda = C.CDLL(build + "/shim/libcuda.so.1")
    rc = cuda.cuInit(0)
    if rc:
        print("error", rc)
        return
    n = C.c_int()
    cuda.cuDeviceGetCount(C.byref(n))
    name = C.create_string_buffer(96)
    cuda.cuDeviceGetName(name, 96, 0)
    total = C.c_size_t()
    cuda.cuDeviceTotalMem_v2(C.byref(total), 0)
    sms = C.c_int()
    cuda.cuDeviceGetAttribute(C.byref(sms), 16, 0)
    uuid = (C.c_ubyte * 16)()
    cuda.cuDeviceGetUuid_v2(uuid, 0)
    ctx, ptr, more = C.c_void_p(), C.c_ulonglong(), C.c_ulonglong()
    assert cuda.cuCtxCreate_v2(C.byref(ctx), 0, 0) == 0
    held = cuda.cuMemAlloc_v2(C.byref(ptr), C.c_size_t(1 << 30))
    past = cuda.cuMemAlloc_v2(C.byref(more), C.c_size_t(total.value))
    print(n.value, name.value.decode(), total.value >> 20, sms.value, bytes(uuid).hex(), held, past, sep="|")
    sys.stdout.flush()
    sys.stdin.readline()


def cuda(visible):
    env = dict(os.environ)
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    child = subprocess.Popen([sys.executable, "-I", __file__, build, "child"], env=env, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    return child, child.stdout.readline().strip().split("|")


def done(child):
    child.stdin.write("\n")
    child.stdin.close()
    child.wait()


failed = []


def check(what, ok, got=""):
    print(("ok    " if ok else "FAIL  ") + what + ("" if ok else "  " + str(got)))
    if not ok:
        failed.append(what)


def main():
    lib = nvml()
    gpu0, gpu1 = handle(lib, 0), handle(lib, 1)
    cur, pend = C.c_uint(), C.c_uint()
    check("NVML MIG mode", lib.nvmlDeviceGetMigMode(gpu0, C.byref(cur), C.byref(pend)) == 0 and cur.value == 1)
    migs = mig_devices(lib, gpu0)
    check("two MIG devices", len(migs) == 2 and not mig_devices(lib, gpu1), len(migs))
    name, uuid = text(lib.nvmlDeviceGetName, migs[1]), text(lib.nvmlDeviceGetUUID, migs[1])
    check("its name and UUID", name.endswith("MIG 3g.40gb") and uuid.startswith("MIG-"), (name, uuid))
    mem = Memory()
    lib.nvmlDeviceGetMemoryInfo(migs[1], C.byref(mem))
    check("its memory", mem.total >> 20 == 39936 and mem.used == 0, mem.total >> 20)
    found = C.c_void_p()
    check("handle by MIG UUID", lib.nvmlDeviceGetHandleByUUID(uuid.encode(), C.byref(found)) == 0
          and found.value == migs[1].value)
    gi = C.c_uint()
    check("its GPU instance ID", lib.nvmlDeviceGetGpuInstanceId(migs[1], C.byref(gi)) == 0 and gi.value == 2)

    child, got = cuda(uuid)
    check("CUDA on the MIG device: one device, the slice's memory and SMs",
          got[:4] == ["1", "NVIDIA A100-SXM4-80GB MIG 3g.40gb", "39936", "42"], got)
    check("its CUDA UUID", got[4:5] == [uuid[4:].replace("-", "")], got)
    check("allocations stop at the slice", got[5:] == ["0", "2"], got)
    lib.nvmlDeviceGetMemoryInfo(migs[1], C.byref(mem))
    other = Memory()
    lib.nvmlDeviceGetMemoryInfo(migs[0], C.byref(other))
    check("memory used is the slice's alone", mem.used == 1 << 30 and other.used == 0, (mem.used, other.used))
    procs = subprocess.run([build + "/vgpu", "smi"], capture_output=True, text=True).stdout
    check("the process table has its GI and CI", any(l.split()[1:4] == ["0", "2", "0"] for l in procs.splitlines()
                                                     if " C " in l), procs)
    check("MIG cannot be disabled under it", lib.nvmlDeviceSetMigMode(gpu0, 0, C.byref(C.c_uint())) == 19)
    done(child)

    for visible, want in ((None, "3g.40gb"), ("0", "3g.40gb"), ("0,1", "3g.40gb")):
        child, got = cuda(visible)
        check("CUDA_VISIBLE_DEVICES=%s shows one MIG device" % visible, got[0] == "1" and got[1].endswith(want), got)
        done(child)
    child, got = cuda("1")
    check("the GPU without MIG is whole", got[0] == "1" and got[3] == "108" and "MIG" not in got[1], got)
    done(child)
    return 1 if failed else 0


if len(sys.argv) > 2:
    cuda_child()
else:
    sys.exit(main())
