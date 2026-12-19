"""Run several training jobs a few at a time, without exhausting the machine's memory.

    python run_queue.py --script stage5_s3.py --jobs s3_snap:0 s3_snap:1 ... --parallel 3

A new job starts only while fewer than --parallel are running AND at least --min-free-gb of
physical RAM is free. If free RAM falls below --floor-gb, the newest job this script started is
stopped and put back in the queue (it only ever stops its own jobs). Jobs whose result file
already exists are skipped, so the same command can be re-run after an interruption.
"""

import argparse
import ctypes
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_gb():
    m = _MemStatus()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2 ** 30


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--script", required=True)
    p.add_argument("--jobs", nargs="+", required=True)
    p.add_argument("--prefix", default=None, help="result file prefix, default: the script's stage name")
    p.add_argument("--parallel", type=int, default=3)
    p.add_argument("--min-free-gb", type=float, default=8.0)
    p.add_argument("--floor-gb", type=float, default=3.0)
    args = p.parse_args()
    prefix = args.prefix or args.script.split("_")[0]
    log = open(os.path.join(HERE, "results", f"{prefix}_log.txt"), "a", encoding="utf-8")

    def done(job):
        v, s = job.split(":")
        return os.path.exists(os.path.join(HERE, "results", f"{prefix}_{v}_s{s}.json"))

    queue = [j for j in args.jobs if not done(j)]
    print(f"{len(args.jobs) - len(queue)} already done, {len(queue)} to run", flush=True)
    running = []  # (job, process)
    while queue or running:
        for job, proc in list(running):
            if proc.poll() is not None:
                running.remove((job, proc))
                print(f"finished {job} (exit {proc.returncode}), free RAM {free_gb():.1f} GB", flush=True)
        f = free_gb()
        if f < args.floor_gb and running:
            job, proc = running.pop()
            proc.kill()
            queue.insert(0, job)
            print(f"free RAM {f:.1f} GB < floor: stopped {job}, will retry later", flush=True)
            time.sleep(60)
            continue
        if queue and len(running) < args.parallel and f >= args.min_free_gb:
            job = queue.pop(0)
            proc = subprocess.Popen([sys.executable, os.path.join(HERE, args.script), "--run", job],
                                    stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
            running.append((job, proc))
            print(f"started {job}, free RAM {f:.1f} GB", flush=True)
            time.sleep(30)  # let it reach its steady memory use before starting the next
            continue
        time.sleep(10)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
