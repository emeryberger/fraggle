"""Capture a Neuron device-memory allocation trace by polling
nrt_dump_device_allocation_info across execution steps, emitting fraggle JSONL.

Each poll is a snapshot of resident device chunks {pa, size, mem_type}. Diffing
consecutive snapshots by physical address (pa) yields alloc (chunk appeared) and
free (chunk vanished) events -- a lifetime trace at poll granularity.
"""
import ctypes, json, sys, os

LIB = "/opt/aws/neuron/lib/libnrt.so.1"
lib = ctypes.CDLL(LIB, use_errno=True)

class MemChunk(ctypes.Structure):
    _fields_ = [("pa", ctypes.c_uint64), ("size", ctypes.c_uint64), ("mem_type", ctypes.c_uint32)]

_fn = lib.nrt_dump_device_allocation_info
_fn.restype = ctypes.c_int
_fn.argtypes = [ctypes.c_int, ctypes.POINTER(MemChunk), ctypes.POINTER(ctypes.c_uint32)]

def snapshot(lnc=0):
    n = ctypes.c_uint32(0)
    if _fn(lnc, None, ctypes.byref(n)) != 0: return None
    arr = (MemChunk * n.value)()
    n2 = ctypes.c_uint32(n.value)
    if _fn(lnc, arr, ctypes.byref(n2)) != 0: return None
    # key by pa; value = (size, mem_type)
    return {c.pa: (c.size, c.mem_type) for c in arr[:n2.value]}

def main():
    out = open(os.environ.get("TRACE_OUT", "/tmp/neuron_trace.jsonl"), "w")
    ts = [0]
    live = {}     # pa -> (size, type)  currently believed live
    ids = {}      # pa -> emitted alloc id (pa can recur after free)
    next_id = [1]
    def diff_emit(snap):
        if snap is None: return
        t = ts[0]; ts[0]+= 1
        cur = set(snap); prev = set(live)
        # frees first (exclusive semantics: freed chunk not live at this ts)
        for pa in prev - cur:
            out.write(json.dumps({"ts": t, "op": "free", "id": ids[pa]}) + "\n")
            del live[pa]; del ids[pa]
        for pa in cur - prev:
            sz = snap[pa][0]
            jid = next_id[0]; next_id[0] += 1
            ids[pa] = jid; live[pa] = snap[pa]
            out.write(json.dumps({"ts": t, "op": "alloc", "id": jid, "size": sz, "addr": pa}) + "\n")
    # ---- workload: a few steps of a small MLP-ish computation ----
    import torch, torch_xla.core.xla_model as xm
    dev = xm.xla_device()
    diff_emit(snapshot())  # baseline (post-init)
    w1 = torch.randn(2048, 4096, device=dev); w2 = torch.randn(4096, 2048, device=dev)
    for step in range(6):
        x = torch.randn(512, 2048, device=dev)
        h = torch.relu(x @ w1)
        y = (h @ w2)
        loss = y.pow(2).sum()
        loss.backward() if y.requires_grad else None
        xm.mark_step(); _ = loss.cpu()
        diff_emit(snapshot())
        sys.stderr.write(f"step {step} captured\n")
    # final free-out
    del w1, w2; xm.mark_step()
    diff_emit(snapshot())
    out.close()
    sys.stderr.write("TRACE DONE\n")

main()
