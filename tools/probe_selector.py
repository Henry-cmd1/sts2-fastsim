"""Start the fast runner, play one start_run, then probe_selector + fast_info; again after a second start_run."""
import json, subprocess, sys, threading, queue, pathlib

info = json.loads((pathlib.Path(__file__).resolve().parent.parent / ".build" / "fastsim.json").read_text(encoding="utf-8"))
runner = pathlib.Path(info["runner"])
p = subprocess.Popen([str(runner / "dotnet.exe"), str(runner / "Sts2Headless.dll")], cwd=str(runner),
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                     text=True, encoding="utf-8", env={**__import__("os").environ, "STS2_QUIET": "1"})
q = queue.Queue()
threading.Thread(target=lambda: [q.put(l) for l in p.stdout] or q.put(None), daemon=True).start()

def read():
    while True:
        line = q.get(timeout=900)
        if line is None:
            raise SystemExit("runner closed")
        if line.startswith("{"):
            return json.loads(line)

def send(cmd):
    p.stdin.write(json.dumps(cmd) + "\n"); p.stdin.flush()
    return read()

def short(d):
    if isinstance(d, dict) and isinstance(d.get("fields"), dict):
        d = {**d, "fields": {k: v for k, v in d["fields"].items() if v != "nested type"}}
    s = json.dumps(d)
    return s if len(s) < 1500 else s[:1500] + "..."

print("ready:", short(read()))
print("probe (fresh):", short(send({"cmd": "probe_selector"})))
for seed in ("FASTV0000", "FASTV0001"):
    r = send({"cmd": "start_run", "character": "Ironclad", "seed": seed})
    print(f"start_run {seed}:", r.get("type"), r.get("decision"), r.get("message"))
    print("probe:", short(send({"cmd": "probe_selector"})))
print("fast_info:", short(send({"cmd": "fast_info"})))
p.stdin.close(); p.kill()
