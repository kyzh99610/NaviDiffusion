"""
studio_loop.py — 🔁 Studio Loop: render your saved settings round after round, unattended, and sort the pictures.

    studio_loop.bat <plan>            plan = settings\\loop\\<plan>.json (or a path); see backend/loop_plan.py for the format
    studio_loop.bat <plan> --attach http://127.0.0.1:7860   use an app that is already open instead of starting one
    studio_loop.bat --resume [run folder]                   go on with a run that the PC or the app cut short (default: the newest one)

Each round renders every saved setting of the plan through the app's own API (exactly what 💾 Load + ✨ Generate do, so
Polish, the detail passes, colour strength, pose control … all apply), then scores each picture on the CPU (faces, hands,
the card's colours and identity, WD14 tags for exposure and artifacts) and files it under
outputs\\loop\\<run>\\{best, ok, review, reject}. Between rounds settings that keep producing keepers keep their share, the
ones you ⭐ in the History tab get more, and the ones that kept nothing for a while are parked. It stops at the plan's
stop time / hour budget / round count, or when a file named STOP appears in the run folder. report.md and report.html
in the run folder say what to keep and what to fix. With "finish" in the plan the best pictures are enlarged at the end (folder final).

Unattended means nobody is there when something breaks: state.json, pending.jsonl and records.jsonl hold where the run is, so a reset costs the
picture being drawn and nothing else; an app the loop started itself is started again when it dies; a nearly full disk ends the run. Pictures are
scored on the CPU while the next ones render.

The app's own heat protection (Settings → cool mode / pause while hot) applies to every picture; the loop also waits
while hot before scoring. Your Generate tab's last session is put back when the loop ends.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
os.environ.setdefault("IMAGEGEN_LOOP", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"      # the loop only scores on the CPU: never open a second GPU context next to the app

from backend import loop_plan as LP  # noqa: E402  (pure, no torch)
from backend import safe_write  # noqa: E402

MAX_FAILS = 3   # generate calls in a row that raise (the app closed or crashed): the loop stops instead of spinning until morning
MAX_RESTARTS = 3   # times a run starts its own app again after it died
MIN_FREE_GB = 3.0  # less free disk space than this ends the run
FINISH_SCALE = 2


def outputs_root() -> Path:
    """The app's config.OUTPUTS_DIR without importing config (that loads torch): IMAGEGEN_OUTPUTS_DIR moves new pictures elsewhere and keeps outputs/ as it is."""
    raw = os.environ.get("IMAGEGEN_OUTPUTS_DIR", "").strip()
    return Path(raw) if raw else APP / "outputs"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- the app
def _get(url, timeout=5, cookies=None):
    req = urllib.request.Request(url, headers={"Cookie": "; ".join(f"{k}={v}" for k, v in cookies.items())} if cookies else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _open_port(port: int) -> bool:
    """Something listens there. Windows takes 2 s to refuse a closed port, and 21 of them made every start 42 s late: 0.25 s is plenty at home."""
    try:
        socket.create_connection(("127.0.0.1", port), 0.25).close()
        return True
    except OSError:
        return False


def running_app(ports=range(7860, 7881)):
    for p in ports:
        if not _open_port(p):
            continue
        try:
            page = _get(f"http://127.0.0.1:{p}/", 2)
            if b"NaviDiffusion" in page or b"ImageGen Studio" in page:      # the second: a copy from before the rename
                return f"http://127.0.0.1:{p}"
        except Exception:
            pass
    return None


def free_port(start=7861):
    for p in range(start, start + 40):
        if not _open_port(p):
            return p
    raise RuntimeError("no free port")


def start_app(subdir: str, port: int, logf: Path):
    env = dict(os.environ, IMAGEGEN_OUTPUT_SUBDIR=subdir)
    fh = open(logf, "a", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(["cmd", "/c", str(APP / "launch.bat"), "--port", str(port), "--no-browser", "--no-pause"],
                            cwd=str(APP), env=env, stdout=fh, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    url = f"http://127.0.0.1:{port}"
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError(f"the app stopped while starting (see {logf})")
        try:
            _get(url + "/", 3)                    # the page answers with and without a login; /config doesn't
            return proc, url
        except Exception:
            time.sleep(1)
    raise RuntimeError("the app did not answer within 10 minutes")


def stop_app(proc):
    if proc and proc.poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)


def _dead(proc) -> bool:
    """The app process is gone (a dying one gets a few seconds)."""
    try:
        proc.wait(timeout=10)
        return True
    except subprocess.TimeoutExpired:
        return False


class Api:
    """The app's named endpoints by component id, from its /config (no positional guessing)."""

    def __init__(self, url):
        from gradio_client import Client
        password = os.environ.get("IMAGEGEN_PASSWORD", "").strip()          # set by an app with a login (app._login) and passed on to this process
        try:
            self.c = Client(url, verbose=False, auth=("navi", password) if password else None)
            cfg = json.loads(_get(url + "/config", 30, dict(self.c.cookies) if password else None))
        except Exception as e:
            if password or "401" in str(e) or "login" in str(e).lower():
                raise RuntimeError(f"no access to {url}: {e}. If the app asks for a login, set IMAGEGEN_PASSWORD to its password") from e
            raise
        self.comp = {c["id"]: c for c in cfg["components"]}
        self.dep = {d["api_name"]: d for d in cfg["dependencies"] if d.get("api_name")}
        for need in ("do_load_settings", "do_generate_ui"):
            if need not in self.dep:
                raise RuntimeError(f"this app has no /{need} endpoint")

    def label(self, cid):
        return str(self.comp[cid].get("props", {}).get("label") or "")

    def default(self, cid):
        return self.comp[cid].get("props", {}).get("value")

    def load(self, name: str) -> tuple[dict, str]:
        out = self.c.predict(name, api_name="/do_load_settings")
        ids = self.dep["do_load_settings"]["outputs"]
        vals = {}
        for cid, v in zip(ids, out):
            if isinstance(v, dict) and v.get("__type__") == "update":
                if "value" in v:
                    vals[cid] = v["value"]
            else:
                vals[cid] = v
        status = str(out[-1]) if out else ""
        return vals, status

    def generate(self, vals: dict, overrides: dict, timeout=3 * 3600):
        args = []
        for cid in self.dep["do_generate_ui"]["inputs"]:
            lab = self.label(cid)
            v = vals.get(cid, self.default(cid))
            for key, ov in overrides.items():   # a key ending in '*' is a prefix ('Seed*'), else the exact label
                if lab == key or (key.endswith("*") and lab.startswith(key[:-1])):
                    v = ov(v) if callable(ov) else ov
            args.append(v)
        return self.c.submit(*args, api_name="/do_generate_ui").result(timeout=timeout)

    def upscale(self, path, scale: int, timeout=1800):
        from gradio_client import handle_file
        return self.c.submit(handle_file(str(path)), scale, "Real-ESRGAN (ONNX)", False, 0.3, api_name="/do_upscale").result(timeout=timeout)


# ---------------------------------------------------------------- scoring
class Scorer:
    def __init__(self, card_name: str):
        import config  # noqa: F401  (paths, HF_HOME)
        from backend import image_score, detail_tools, wd_tagger, thermal
        self.IS, self.DT, self.WD, self.TH = image_score, detail_tools, wd_tagger, thermal
        self.card, self.identity = None, None
        if card_name:
            from backend import character_cards as CC
            self.card = CC.load_card(card_name)
            if not self.card:
                log(f"⚠ card {card_name!r} not found: scoring without identity")
            else:
                self.identity = self.card.get("identity")

    def wait_cool(self):
        try:
            prefs = json.loads((APP / "settings" / "_prefs.json").read_text(encoding="utf-8"))
            self.TH.set_limit(prefs.get("thermal_limit", 0.0))
            waited = self.TH.wait_cool()
            if waited >= 5:
                log(f"🌡 waited {waited:.0f} s to cool before scoring")
        except Exception:
            pass

    def score(self, img, prompt: str) -> dict:
        tags = (self.card or {}).get("tags") or prompt
        sc = self.IS.score_images([img], tags, identity=self.identity)[0]
        faces = len(self.DT.detect_faces(img, "anime") or [])
        off, judged = self.DT.hands_look_off(img)
        wd = self.WD.tag_image(img, general_threshold=min(0.3, LP.HOLD_THRESHOLD))    # low enough for the stray-object check's holding* tags
        probs = dict(wd["general"])
        probs["explicit"] = max(probs.get("explicit", 0.0), wd["rating"].get("explicit", 0.0))
        return dict(stars=sc.get("stars"), flags=sc.get("flags") or [], faces=faces, hands_off=off, hands=judged, tags=probs)


# ---------------------------------------------------------------- the run
def favourites() -> set:
    try:
        return set(json.loads((APP / "settings" / "_favourites.json").read_text(encoding="utf-8")))
    except Exception:
        return set()


class Filing:
    """Scores pictures on a thread of its own and files them, so the graphics card draws the next ones meanwhile. pending.jsonl names every
    rendered picture before it is scored: after a crash the ones without a record are found there."""

    def __init__(self, run: Path, plan: dict, scorer, records: list):
        self.run, self.plan, self.scorer, self.records = run, plan, scorer, records
        self.q: queue.Queue = queue.Queue(maxsize=16)      # far behind the renderer: put() waits
        self.thread = threading.Thread(target=self._work, name="loop-scoring", daemon=True)
        self.thread.start()

    def add(self, file, note: bool = True, **info):
        job = dict(info, file=str(file))
        if note:
            with open(self.run / "pending.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(job, ensure_ascii=False) + "\n")
        self.q.put(job)

    def wait(self):
        self.q.join()

    def _work(self):
        while True:
            job = self.q.get()
            try:
                self._file(job)
            except Exception:
                log("⚠ filing failed:", traceback.format_exc())
            finally:
                self.q.task_done()

    def _file(self, job: dict):
        from PIL import Image
        f = Path(job["file"])
        self.scorer.wait_cool()
        rec = {}
        try:
            with Image.open(f) as im:
                im.load()
                rec = json.loads(dict(im.info).get("imagegen") or "{}")
                s = self.scorer.score(im.convert("RGB"), rec.get("prompt", ""))
            v, why = LP.verdict(s, s["tags"], s["faces"], self.plan["gate"], s["hands_off"], prompt=rec.get("prompt", ""))
        except Exception as e:
            s, v, why = {}, "review", [f"scoring failed: {e}"]
        dest = self.run / v / f.name
        if f != dest:
            shutil.move(str(f), str(dest))
        r = dict(file=str(dest), settings=job["settings"], round=job["round"], seed=rec.get("seed"), verdict=v, why=why,
                 stars=s.get("stars"), faces=s.get("faces"), hands_off=s.get("hands_off"),
                 favourite=f.name in favourites(), secs=job.get("secs"),
                 prompt=str(rec.get("prompt") or "")[:3000], **({"explore": True} if job.get("explore") else {}))
        with open(self.run / "records.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.records.append(r)


def finish(api, run: Path, raw: Path, records: list) -> list:
    """Enlarge the run's best pictures into final/ (the originals stay where they are)."""
    plan = LP.read_json(run / "plan.json", {})
    out = []
    todo = LP.finalists(records, int(plan.get("finish") or 0))
    if todo:
        (run / "final").mkdir(exist_ok=True)
        log(f"enlarging the {len(todo)} best picture(s) {FINISH_SCALE}×")
    for r in todo:
        src = Path(r["file"])
        dest = run / "final" / f"{src.stem}_{FINISH_SCALE}x.png"
        if not dest.exists():
            if (run / "STOP").exists():
                break
            try:
                names = [raw / Path(n).name for n in LP.saved_names(api.upscale(src, FINISH_SCALE))]
                got = next((n for n in names if n.is_file()), None)
                if got is None:
                    raise RuntimeError("the app named no file")
                shutil.move(str(got), str(dest))
            except Exception as e:
                log(f"⚠ enlarging {src.name} failed: {str(e)[:160]}")
                continue
        out.append(str(dest))
    return out


def write_reports(run: Path, plan: dict, records: list, stopped: str, minutes: float, finals: list | None = None):
    records = list(records)            # the scoring thread may be adding to it
    text = LP.report_md(plan, records, stopped, minutes, finals)
    safe_write.write_text(run / "report.md", text)
    rows = []
    for name in dict.fromkeys(r["settings"] for r in records):
        recs = sorted([r for r in records if r["settings"] == name], key=LP.rank_key)
        tiles = "".join(
            f'<figure class="{r["verdict"]}"><a href="{html.escape(os.path.relpath(r["file"], run))}">'
            f'<img loading="lazy" src="{html.escape(os.path.relpath(r["file"], run))}"></a>'
            f'<figcaption>{r["verdict"]} · {r.get("stars")}★ · seed {r.get("seed")}<br>{html.escape("; ".join(r.get("why") or []))}</figcaption></figure>'
            for r in recs)
        rows.append(f"<h2>{html.escape(name)}</h2><div class=grid>{tiles}</div>")
    css = ("body{font:14px system-ui;margin:16px;background:#111;color:#ddd}.grid{display:flex;flex-wrap:wrap;gap:8px}"
           "figure{margin:0;width:200px}img{width:200px;border-radius:6px}figcaption{font-size:12px}"
           ".best img{outline:3px solid #4c4}.ok img{outline:2px solid #888}.review img{outline:2px solid #c90}.reject img{opacity:.45}")
    safe_write.write_text(run / "report.html", f"<!doctype html><meta charset=utf-8><title>Studio Loop</title><style>{css}</style>"
                                               f"<pre>{html.escape(text)}</pre>{''.join(rows)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Studio Loop: render saved settings round after round and sort the pictures.")
    ap.add_argument("plan", nargs="?", default="")
    ap.add_argument("--attach", default="", help="URL of an app that is already running")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--raw", default="", help="with --attach: the folder the app saves to (its outputs folder)")
    ap.add_argument("--resume", nargs="?", const="latest", default="", help="go on with an interrupted run (its folder; default the newest one)")
    a = ap.parse_args(argv)

    # attached to an app (the 🔁 tab does it, with --raw = that app's outputs folder): the run folder sits in that folder, where the tab looks for it
    loop_root = (Path(a.raw) if (a.attach and a.raw) else outputs_root()) / "loop"
    state: dict = {}
    if a.resume:
        run = LP.interrupted_run(loop_root) if a.resume == "latest" else Path(a.resume)
        state = LP.read_json(run / "state.json", {}) if run else {}
        if not state:
            raise SystemExit("no interrupted run to go on with")
        if state.get("ended"):
            raise SystemExit(f"{run.name} has ended ({state['ended']}): start the plan again instead")
        plan = LP.load_plan(run / "plan.json")
        (run / "STOP").unlink(missing_ok=True)
    else:
        if not a.plan:
            raise SystemExit("name a plan, or --resume")
        pp = Path(a.plan)
        if not pp.exists():
            pp = APP / "settings" / "loop" / (a.plan if a.plan.endswith(".json") else a.plan + ".json")
        plan = LP.load_plan(pp)
        run = loop_root / f"{pp.stem}_{dt.datetime.now().strftime('%Y%m%d-%H%M')}"
    missing = [p["settings"] for p in plan["presets"] if not (APP / "settings" / f"{p['settings']}.json").exists()]
    if missing:
        raise SystemExit(f"saved settings not found: {', '.join(missing)}")

    for v in LP.VERDICTS:
        (run / v).mkdir(parents=True, exist_ok=True)
    if not a.resume:
        safe_write.write_text(run / "plan.json", json.dumps(plan, indent=1, ensure_ascii=False))
    log(f"run folder {run}")

    sess = APP / "settings" / "_last_session.json"
    sess_bak = run / "_last_session.before.json"
    if sess.exists() and not a.resume:          # a resumed run keeps the session saved before its first start
        shutil.copy2(sess, sess_bak)

    proc, own_app = None, None
    if a.attach:
        url, raw = a.attach.rstrip("/"), (Path(a.raw) if a.raw else outputs_root())
    else:
        other = running_app()
        if other:
            raise SystemExit(f"NaviDiffusion is already open at {other}: close it (two apps on one GPU spill VRAM) "
                             f"or pass --attach {other}")
        port = a.port or free_port()
        sub = f"loop/{run.name}/raw"
        raw = outputs_root() / sub          # where the app it starts saves (it gets the same IMAGEGEN_OUTPUTS_DIR)

        def own_app():
            log(f"starting the app on port {port} …")
            return start_app(sub, port, run / "app.log")
        proc, url = own_app()

    records = LP.read_lines(run / "records.jsonl") if a.resume else []
    started = dt.datetime.now() - dt.timedelta(minutes=float(state.get("minutes") or 0))      # the hour budget counts the time it ran
    rnd = max(1, int(state.get("round") or 1))
    counts = {p["settings"]: p["count"] for p in plan["presets"]}
    counts.update({k: int(v) for k, v in (state.get("counts") or {}).items() if k in counts})
    done = [n for n in state.get("done") or [] if n in counts]          # settings of this round that are finished
    issued = int(state.get("issued") or 0)                             # pictures asked for so far: numbers the seeds of a plan with a seed base
    stopped, fails, restarts, finals = "", 0, 0, []

    def minutes() -> float:
        return (dt.datetime.now() - started).total_seconds() / 60

    def save_state(ended: str = ""):
        safe_write.write_text(run / "state.json", json.dumps(dict(round=rnd, counts=counts, done=done, issued=issued, minutes=round(minutes(), 2),
                                                                  ended=ended), ensure_ascii=False, indent=1))

    filing = None
    try:
        save_state()
        api = Api(url)
        filing = Filing(run, plan, Scorer(plan["card"]), records)
        if a.resume:
            left = LP.unscored(run, records)
            log(f"⏯ going on at round {rnd}: {len(records)} pictures so far, {len(left)} still to score, {minutes():.0f} min used")
            for d in left:
                filing.add(note=False, **d)
        while True:
            stopped = LP.should_stop(plan, started, dt.datetime.now(), rnd, counts)
            if stopped:
                break
            log(f"— round {rnd}: {counts}")
            for p in plan["presets"]:
                n = counts.get(p["settings"], 0)
                if not n or p["settings"] in done:
                    continue
                if (run / "STOP").exists():
                    stopped = "STOP file"
                    break
                if LP.should_stop(plan, started, dt.datetime.now(), rnd, {"x": 1}):
                    break
                free = shutil.disk_usage(run).free / 1024 ** 3
                if free < MIN_FREE_GB:
                    stopped = f"only {free:.1f} GB free on the disk"
                    break
                vals, status = api.load(p["settings"])
                ov = {"Batch Size": n}
                if plan["seed_base"] >= 0:
                    ov["Seed*"] = plan["seed_base"] + rnd * 1000 + issued
                else:
                    ov["Seed*"] = -1
                if p["prompt_suffix"]:
                    ov["Prompt"] = (lambda suf: (lambda v: (str(v or "").rstrip(", ") + ", " + suf)))(p["prompt_suffix"])
                if plan["polish"]:
                    ov["✨ Polish*"] = plan["polish"]
                # explore around the keepers (plan "explore"): from round 2 a share of the pictures are close relatives of this setting's best
                # picture so far — its seed (so the same wildcard picks) + a random variation seed at EXPLORE_STRENGTH, one call each
                n_new, n_exp = LP.explore_split(n, plan["explore"], rnd) if rnd > 1 else (n, 0)
                seed_b = LP.best_seed(list(records), p["settings"]) if n_exp else None
                if seed_b is None:
                    n_new, n_exp = n, 0
                drawn = LP.drawn(run, p["settings"], rnd) if a.resume else []       # by this round before the crash: only the rest is drawn
                n_exp = max(0, n_exp - sum(drawn))
                n_new = max(0, n_new - (len(drawn) - sum(drawn)))
                jobs = ([(dict(ov, **{"Batch Size": n_new}), False)] if n_new else []) + [
                    (dict(ov, **{"Batch Size": 1, "Seed*": seed_b, "Variation seed*": -1, "Variation strength": LP.EXPLORE_STRENGTH}), True)
                    for _ in range(n_exp)]
                while jobs:
                    ov_j, exploring = jobs[0]
                    t0 = time.time()
                    try:
                        res = api.generate(vals, ov_j)
                        fails = 0
                    except Exception as e:
                        log(f"⚠ {p['settings']}: generate failed: {e}")
                        if own_app and _dead(proc) and restarts < MAX_RESTARTS:
                            restarts += 1
                            log(f"the app closed: starting it again ({restarts} of {MAX_RESTARTS})")
                            proc, url = own_app()
                            api = Api(url)
                            vals, status = api.load(p["settings"])
                            continue                     # the same pictures again
                        jobs.pop(0)
                        fails += 1
                        if fails >= MAX_FAILS:            # the app is gone or broken: stop instead of spinning until morning
                            stopped = f"{fails} generates in a row failed (last: {str(e)[:120]})"
                            break
                        continue
                    jobs.pop(0)
                    issued += int(ov_j["Batch Size"])
                    new = LP.own_files(raw, res, t0, bool(a.attach))
                    secs = time.time() - t0
                    log(f"{p['settings']}: {len(new)} picture(s) in {secs:.0f} s" + (f" (variation of seed {seed_b})" if exploring else ""))
                    if a.attach and not new:
                        log(f"⚠ {p['settings']}: the app's result names no picture in {raw} (is --raw its outputs folder?)")
                    for f in new:
                        filing.add(f, settings=p["settings"], round=rnd, secs=round(secs / max(1, len(new)), 1), explore=exploring)
                    save_state()
                if stopped:
                    break
                done.append(p["settings"])
                save_state()
                write_reports(run, plan, records, "", minutes())
            filing.wait()                          # the next round's shares need this round's verdicts
            if stopped:
                break
            favs = favourites()
            for r in records:                      # stars given in the History tab during the run count too
                r["favourite"] = r["favourite"] or Path(r["file"]).name in favs
            stopped = LP.should_stop(plan, started, dt.datetime.now(), rnd, {"x": 1})
            if stopped:
                break
            counts = LP.next_counts(plan, LP.preset_stats(records))
            rnd, done = rnd + 1, []
            save_state()
        if stopped != "STOP file" and not fails:
            finals = finish(api, run, raw, records)
    except KeyboardInterrupt:
        stopped = "interrupted"
    except Exception:
        stopped = "error: " + traceback.format_exc().splitlines()[-1]
        log(traceback.format_exc())
    finally:
        if filing and stopped != "interrupted":
            filing.wait()
        stop_app(proc)
        if sess_bak.exists():
            shutil.copy2(sess_bak, sess)
        write_reports(run, plan, records, stopped, minutes(), finals)
        # an error or a closed app can be picked up again with --resume; a finished or stopped run is over
        save_state("" if stopped.startswith("error") or fails >= MAX_FAILS or stopped == "interrupted" else stopped or "done")
        log(f"stopped: {stopped}. {len(records)} pictures. Report: {run / 'report.html'}")
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
