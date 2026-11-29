"""蒸馏监控看板: 标准库 http.server, 无第三方依赖。

页面: distill/static/index.html
数据: 直接读缓存 meta、各 run 的 events.jsonl/summary, 不持有训练状态,
因此训练进程与看板进程可以分开, 看板随时重启。
"""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from .cache import TeacherCache, load_teacher_val
from .config import CLASS_NAMES, Config
from .data import AugmentedIndex, generate_data
from .metrics import confusion_counts

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


class DashboardApp:
    """聚合输出目录下的缓存与全部训练 run。"""

    def __init__(self, out_dir: str, cfg: Config | None = None):
        self.out_dir = out_dir
        self.cfg_path = os.path.join(out_dir, "config.json")
        if cfg is not None:
            cfg.save(self.cfg_path)
        self.cfg = cfg or Config.load(self.cfg_path)
        self._cache_lock = threading.Lock()

    # ------------------------------------------------ 缓存

    def cache_dir(self, top_k: int) -> str:
        tag = "full" if top_k in (0, self.cfg.n_classes) else f"top{top_k}"
        return os.path.join(self.out_dir, f"cache_{tag}")

    def open_cache(self, top_k: int) -> TeacherCache | None:
        d = self.cache_dir(top_k)
        if not os.path.exists(os.path.join(d, TeacherCache.META)):
            return None
        return TeacherCache(d)

    def cache_info(self, top_k: int) -> dict | None:
        cache = self.open_cache(top_k)
        if cache is None:
            return None
        info = cache.progress()
        info["dir"] = cache.dir
        return info

    def all_caches(self) -> list[dict]:
        out = []
        for name in sorted(os.listdir(self.out_dir)):
            if name.startswith("cache_"):
                meta = os.path.join(self.out_dir, name, TeacherCache.META)
                if os.path.exists(meta):
                    with open(meta, encoding="utf-8") as f:
                        m = json.load(f)
                    out.append({"tag": name.removeprefix("cache_"),
                                **TeacherCache(os.path.join(self.out_dir, name)).progress()})
        return out

    # ------------------------------------------------ 训练 run

    def runs_dir(self) -> str:
        return os.path.join(self.out_dir, "runs")

    def list_runs(self) -> list[dict]:
        rd = self.runs_dir()
        if not os.path.isdir(rd):
            return []
        out = []
        for name in sorted(os.listdir(rd)):
            run = os.path.join(rd, name)
            summary_p = os.path.join(run, "summary.json")
            summary = json.load(open(summary_p, encoding="utf-8")) if os.path.exists(summary_p) else None
            events = os.path.join(run, "events.jsonl")
            n_events = sum(1 for _ in open(events, encoding="utf-8")) if os.path.exists(events) else 0
            out.append({"name": name, "summary": summary, "n_events": n_events})
        return out

    def read_events(self, run: str) -> list[dict]:
        p = os.path.join(self.runs_dir(), run, "events.jsonl")
        if not os.path.exists(p):
            return []
        with open(p, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    # ------------------------------------------------ 样本抽查

    def _aug_data(self):
        train, _val = generate_data(self.cfg)
        return train, AugmentedIndex(train, self.cfg)

    def aug_sample(self, sample_i: int, aug_a: int) -> dict:
        train, aug = self._aug_data()
        pos = sample_i * self.cfg.n_aug + aug_a
        ds = aug.build_range(pos, pos + 1, self.cfg)
        resp = {"kind": "aug", "i": sample_i, "a": aug_a, "position": pos,
                "label": int(train.y[sample_i]),
                "label_name": CLASS_NAMES[train.y[sample_i]],
                "x": ds.X[0].round(4).tolist()}
        for cache in [self.open_cache(k) for k in self._known_topks()]:
            if cache is None or pos >= cache.done:
                continue
            probs = cache.get_probs([pos])[0]
            resp[f"teacher_{cache.top_k}"] = self._prob_payload(probs, train.y[sample_i])
        return resp

    def val_sample(self, sample_i: int, run: str | None) -> dict:
        _train, val = generate_data(self.cfg)
        y = int(val.y[sample_i])
        resp = {"kind": "val", "i": sample_i, "label": y,
                "label_name": CLASS_NAMES[y], "x": val.X[sample_i].round(4).tolist()}
        for top_k in self._known_topks():
            cache = self.open_cache(top_k)
            if cache is None:
                continue
            vp = os.path.join(cache.dir, TeacherCache.VAL_DIR, "probs.npy")
            if os.path.exists(vp):
                d_probs = np.load(vp)
                resp[f"teacher_{top_k}"] = self._prob_payload(d_probs[sample_i], y)
                break  # 老师验证输出与 top_k 无关, 取一份即可
        if run:
            sp = os.path.join(self.runs_dir(), run, "student_val.npz")
            if os.path.exists(sp):
                d = np.load(sp)
                resp["student"] = self._prob_payload(d["probs"][sample_i], y)
        return resp

    def _known_topks(self) -> list[int]:
        ks = []
        for c in self.all_caches():
            ks.append(c["top_k"])
        return sorted(set(ks))

    @staticmethod
    def _prob_payload(probs: np.ndarray, y: int) -> dict:
        order = np.argsort(-probs)
        return {
            "probs": np.round(probs, 5).tolist(),
            "pred": int(probs.argmax()),
            "pred_name": CLASS_NAMES[int(probs.argmax())],
            "correct": bool(probs.argmax() == y),
            "top3": [{"cls": int(c), "name": CLASS_NAMES[int(c)],
                      "p": float(round(float(probs[c]), 5))} for c in order[:3]],
        }

    # ------------------------------------------------ 类别分析

    def class_report(self, run: str | None = None) -> dict:
        _train, val = generate_data(self.cfg)
        cache = None
        for k in self._known_topks():
            cache = self.open_cache(k)
            vp = os.path.join(cache.dir, TeacherCache.VAL_DIR, "probs.npy") if cache else ""
            if cache and os.path.exists(vp):
                break
            cache = None
        if cache is None:
            return {"classes": []}
        td = load_teacher_val(cache.dir)
        t_probs, y = td["probs"], td["y"]
        t_rec = []
        for c in range(self.cfg.n_classes):
            m = y == c
            t_rec.append(float((t_probs[m].argmax(1) == c).mean()) if m.any() else None)
        student = None
        if run:
            sp = os.path.join(self.runs_dir(), run, "student_val.npz")
            if os.path.exists(sp):
                sd = np.load(sp)
                s_probs = sd["probs"]
                s_rec = [float((s_probs[y == c].argmax(1) == c).mean())
                         if (y == c).any() else None
                         for c in range(self.cfg.n_classes)]
                student = {"recall": s_rec,
                           "confusion": confusion_counts(s_probs, y, self.cfg.n_classes).tolist()}
        return {
            "classes": [{"cls": c, "name": CLASS_NAMES[c],
                         "teacher_recall": t_rec[c],
                         "student_recall": student["recall"][c] if student else None,
                         "gap": (None if student is None or t_rec[c] is None
                                 else round(t_rec[c] - student["recall"][c], 4)),
                         "n_samples": int((y == c).sum())}
                        for c in range(self.cfg.n_classes)],
            "teacher_confusion": confusion_counts(t_probs, y, self.cfg.n_classes).tolist(),
            "student_confusion": student["confusion"] if student else None,
            "weak_class_threshold": self.cfg.weak_class_threshold,
            "weak_class_weight": self.cfg.weak_class_weight,
        }


# ---------------------------------------------------------------- HTTP

class _Handler(BaseHTTPRequestHandler):
    app: DashboardApp = None  # 由 server 注入

    def log_message(self, *args):  # 静默默认访问日志
        pass

    def _send(self, obj, code=200, ctype="application/json; charset=utf-8"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, rel: str, ctype: str):
        path = os.path.join(STATIC_DIR, rel)
        if not os.path.exists(path):
            return self._send({"error": "not found"}, 404)
        with open(path, "rb") as f:
            self._send(f.read(), ctype=ctype)

    def do_GET(self):
        parsed = urlparse(self.path)
        route, qs = parsed.path, parse_qs(parsed.query)

        def q(name, default=None):
            return qs.get(name, [default])[0]

        try:
            if route in ("/", "/index.html"):
                return self._file("index.html", "text/html; charset=utf-8")
            if route == "/app.js":
                return self._file("app.js", "application/javascript; charset=utf-8")
            if route == "/style.css":
                return self._file("style.css", "text/css; charset=utf-8")
            if route == "/api/state":
                return self._send({"config": self.app.cfg.to_dict(),
                                   "class_names": CLASS_NAMES,
                                   "caches": self.app.all_caches(),
                                   "runs": self.app.list_runs()})
            if route == "/api/run":
                return self._send({"events": self.app.read_events(q("name", ""))})
            if route == "/api/sample/aug":
                return self._send(self.app.aug_sample(int(q("i", 0)), int(q("a", 0))))
            if route == "/api/sample/val":
                return self._send(self.app.val_sample(int(q("i", 0)), q("run")))
            if route == "/api/classes":
                return self._send(self.app.class_report(q("run")))
            return self._send({"error": "unknown route"}, 404)
        except FileNotFoundError as e:
            return self._send({"error": str(e)}, 404)
        except Exception as e:  # noqa: BLE001
            return self._send({"error": f"{type(e).__name__}: {e}"}, 500)


def serve(app: DashboardApp, host: str = "127.0.0.1", port: int = 8765,
          open_browser: bool = False) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), _Handler)
    _Handler.app = app
    if open_browser:
        import webbrowser
        threading.Timer(0.5, lambda: webbrowser.open(f"http://{host}:{port}/")).start()
    return httpd
