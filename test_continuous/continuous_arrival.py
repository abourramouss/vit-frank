#!/usr/bin/env python3.11
"""
Continuous-arrival simulator for IREE inference.

Producer fires frames at a fixed rate (default 60 fps).
Worker consumes them through an IREE VMFB.
Records end-to-end latency (arrival → result) and queue depth over time.

Usage:
    python3.8 continuous_arrival.py --arrival-fps 60 --duration 15 --workers 1 --batch 1
"""
import argparse, time, threading, queue, statistics, json, os
import numpy as np
import iree.runtime as rt

def build_session(vmfb_path, device="cuda"):
    config = rt.Config(device)
    ctx = rt.SystemContext(config=config)
    ctx.add_vm_module(rt.VmModule.from_file(config.vm_instance, vmfb_path))
    return ctx.modules.module


def producer(arrival_q, arrival_fps, duration, stop_flag, x_shape):
    period = 1.0 / arrival_fps
    t0 = time.perf_counter()
    i = 0
    # One reusable random payload — content doesn't matter for latency measurement.
    x = np.random.randn(*x_shape).astype(np.float32)
    while not stop_flag.is_set() and (time.perf_counter() - t0) < duration:
        deadline = t0 + (i + 1) * period
        arrival_q.put((i, time.perf_counter(), x))
        i += 1
        sleep_for = deadline - time.perf_counter()
        if sleep_for > 0:
            time.sleep(sleep_for)
    arrival_q.put(None)  # sentinel


def worker(idx, arrival_q, done_events, run_fn, fn_name):
    while True:
        item = arrival_q.get()
        if item is None:
            arrival_q.put(None)       # re-propagate for other workers
            return
        req_id, t_arrival, x = item
        t_dispatch = time.perf_counter()
        _ = run_fn(x)
        t_done = time.perf_counter()
        done_events.append((req_id, t_arrival, t_dispatch, t_done, idx))


def monitor_queue_depth(arrival_q, depths, stop_flag, interval=0.05):
    while not stop_flag.is_set():
        depths.append((time.perf_counter(), arrival_q.qsize()))
        time.sleep(interval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vmfb", default="/home/bourram/vit-frank/vit_cuda.vmfb")
    ap.add_argument("--function", default="main")
    ap.add_argument("--arrival-fps", type=float, default=60.0)
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1, help="batch dim of VMFB's function")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    mod = build_session(args.vmfb, args.device)
    run_fn = getattr(mod, args.function)
    x_shape = (args.batch, 3, 224, 224)

    # Warmup
    warm = np.random.randn(*x_shape).astype(np.float32)
    for _ in range(5):
        _ = run_fn(warm)

    arrival_q = queue.Queue()
    done_events = []
    depths = []
    stop_flag = threading.Event()

    mon_t = threading.Thread(target=monitor_queue_depth,
                              args=(arrival_q, depths, stop_flag), daemon=True)
    mon_t.start()

    worker_threads = [threading.Thread(target=worker,
                        args=(i, arrival_q, done_events, run_fn, args.function))
                      for i in range(args.workers)]
    for t in worker_threads: t.start()

    producer(arrival_q, args.arrival_fps, args.duration, stop_flag, x_shape)
    # Wait for workers to finish the queue
    for t in worker_threads: t.join()
    stop_flag.set()

    # ── stats ─────────────────────────────────────────────
    e2e   = [(d - a) * 1000 for _, a, _, d, _ in done_events]   # arrival → done (ms)
    queue_time = [(disp - a) * 1000 for _, a, disp, _, _ in done_events]  # time in queue
    serve_time = [(d - disp) * 1000 for _, _, disp, d, _ in done_events]  # IREE invoke

    def stats(name, xs):
        if not xs: return
        s = sorted(xs)
        print(f"  {name:<18} mean={statistics.mean(xs):7.1f}  "
              f"p50={s[len(s)//2]:7.1f}  "
              f"p95={s[int(len(s)*0.95)]:7.1f}  "
              f"p99={s[int(len(s)*0.99)]:7.1f}  "
              f"max={max(xs):7.1f} ms")

    processed = len(done_events)
    throughput = processed * args.batch / args.duration
    print(f"\narrival-fps={args.arrival_fps}  workers={args.workers}  batch={args.batch}")
    print(f"processed={processed} requests ({processed*args.batch} frames) "
          f"in {args.duration}s  ->  {throughput:.1f} frames/s")
    stats("end-to-end",    e2e)
    stats("queue-wait",    queue_time)
    stats("serve-time",    serve_time)

    max_depth = max(d for _, d in depths) if depths else 0
    print(f"peak queue depth:   {max_depth}")

    out = {
        "args": vars(args),
        "throughput_fps": throughput,
        "e2e_ms": e2e, "queue_wait_ms": queue_time, "serve_ms": serve_time,
        "queue_depth": depths,
    }
    path = f"run_{args.arrival_fps:.0f}fps_w{args.workers}_b{args.batch}.json"
    with open(path, "w") as f: json.dump(out, f)
    print(f"raw data → {path}")


if __name__ == "__main__":
    main()
