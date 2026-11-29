"""端到端演示:

1. 固定种子训练老师
2. 后台分片构建 top-K 老师缓存(带节奏延迟, 模拟老师很慢)
3. 缓存完成约 20% 时学生就开训(需求 5), 训练中缓存继续补齐
4. 同一份老师输出分别构建 完整 / top-5 / top-3 缓存, 各训一个学生(需求 2)
5. 启动 Web 看板

用法: python demo.py [--out outputs/demo] [--no-server] [--port 8765]
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from distill.cache import TeacherCache
from distill.config import Config
from distill.data import AugmentedIndex
from distill.pipeline import build_cache, prepare_teacher, train_student
from distill.server import DashboardApp, serve
from distill.train import RunLogger, TrainOptions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/demo")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-server", action="store_true")
    ap.add_argument("--pace", type=float, default=0.15,
                    help="每个缓存分片的模拟耗时(s), 用于演示部分缓存先训")
    args = ap.parse_args()

    cfg = Config()
    os.makedirs(args.out, exist_ok=True)
    cfg.save(os.path.join(args.out, "config.json"))

    logger = RunLogger(os.path.join(args.out, "runs", "_teacher"))
    print("[1/4] 训练老师模型 ...")
    train_ds, val_ds, teacher = prepare_teacher(cfg, args.out, logger)
    from distill.metrics import accuracy
    print(f"      老师 训练集 acc={accuracy(teacher.forward(train_ds.X), train_ds.y):.4f} "
          f"验证集 acc={accuracy(teacher.forward(val_ds.X), val_ds.y):.4f}")
    logger.close()

    aug_index = AugmentedIndex(train_ds, cfg)
    print(f"[2/4] 增强样本共 {len(aug_index)} 条 (n_aug={cfg.n_aug}), "
          f"后台开始构建 top-{cfg.cache_top_k} 缓存(模拟老师慢速) ...")

    stop_flag = {"stop": False}
    bg_error = []

    def background_build():
        try:
            build_cache(cfg, args.out, teacher, aug_index,
                        cfg.cache_top_k, pace_sleep=args.pace,
                        should_stop=lambda: stop_flag["stop"])
        except Exception as e:  # noqa: BLE001
            bg_error.append(e)

    t = threading.Thread(target=background_build, daemon=True)
    t.start()

    # 等缓存覆盖 >=20% 再让学生开训
    cache_dir = os.path.join(args.out, f"cache_top{cfg.cache_top_k}")
    while True:
        if bg_error:
            raise bg_error[0]
        if os.path.exists(os.path.join(cache_dir, TeacherCache.META)):
            prog = TeacherCache(cache_dir).progress()
            if prog["fraction"] >= 0.2:
                break
        time.sleep(0.1)
    prog = TeacherCache(cache_dir).progress()
    print(f"[3/4] 缓存只完成 {prog['done']}/{prog['total']} "
          f"({prog['fraction']:.0%}), 学生先用已就绪部分开训 ...")

    partial_cache = TeacherCache(cache_dir)
    summary_partial = train_student(
        cfg, args.out, partial_cache, aug_index,
        run_name=f"student_top{cfg.cache_top_k}_partial",
        opts=TrainOptions(downweight_weak=True))
    print(f"      部分缓存训练完成: 学生 val_acc={summary_partial['student_val_acc']:.4f} "
          f"老师 val_acc={summary_partial['teacher_val_acc']:.4f}")

    t.join()
    if bg_error:
        raise bg_error[0]
    print("      后台缓存已全部完成, 用完整缓存再训同一个学生 ...")
    full_topk = TeacherCache(cache_dir)
    train_student(cfg, args.out, full_topk, aug_index,
                  run_name=f"student_top{cfg.cache_top_k}")

    # 不同保留数量对比: 完整输出 + top-3
    for k in (0, 3):
        tag = "full" if k == 0 else f"top{k}"
        print(f"      构建 {tag} 缓存并训练学生 ...")
        c = build_cache(cfg, args.out, teacher, aug_index, k)
        train_student(cfg, args.out, c, aug_index, run_name=f"student_{tag}")
        ratio = c.train_bytes() / max(1, c.logical_array_bytes())
        print(f"      {tag}: 训练缓存 {c.train_bytes()/1024:.1f}KB "
              f"(含验证 {c.bytes_on_disk()/1024:.1f}KB), 压缩比 {ratio:.3f}")

    print("[4/4] 全部训练结束。")
    if args.no_server:
        return
    app = DashboardApp(args.out, cfg)
    httpd = serve(app, port=args.port, open_browser=True)
    print(f"看板已启动: http://127.0.0.1:{args.port}/  (Ctrl+C 退出)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        stop_flag["stop"] = True
        httpd.shutdown()


if __name__ == "__main__":
    main()
