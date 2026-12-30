r"""
Run the CPU test suite in parallel (about 4x faster than run_tests.py alone).

    python-3.12\python.exe ImageGenApp\run_tests_parallel.py [shards]

Starts `run_tests.py --shard K/N` N times with FORCE_CPU=1, so no process opens the graphics card, and prints one summary.
"""
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent.resolve()


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, min(4, (os.cpu_count() or 2) // 2))
    env = dict(os.environ, FORCE_CPU="1", PYTHONUTF8="1", OMP_NUM_THREADS="2")
    started = time.time()
    logs = [Path(tempfile.gettempdir()) / f"imagegen_tests_{os.getpid()}_{k}.log" for k in range(1, n + 1)]
    procs = []
    for k, log in enumerate(logs, 1):
        with open(log, "w", encoding="utf-8") as fh:
            procs.append(subprocess.Popen([sys.executable, "-u", str(HERE / "run_tests.py"), "--shard", f"{k}/{n}"],
                                          cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT))
    totals, bad = [0, 0, 0], False
    for k, (proc, log) in enumerate(zip(procs, logs), 1):
        code = proc.wait()
        text = log.read_text(encoding="utf-8", errors="replace")
        found = re.search(r"RESULTS: (\d+) passed, (\d+) failed, (\d+) skipped", text)
        if found:
            totals = [a + int(b) for a, b in zip(totals, found.groups())]
        if code or not found:
            bad = True
            print(f"--- shard {k}/{n} exited with {code}, full log: {log}")
            print("\n".join(line for line in text.splitlines() if line.startswith("  ❌")) or text[-3000:])
        else:
            log.unlink(missing_ok=True)
    print(f"RESULTS: {totals[0]} passed, {totals[1]} failed, {totals[2]} skipped in {time.time() - started:.0f} s ({n} shards)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
