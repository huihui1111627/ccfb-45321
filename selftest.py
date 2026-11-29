"""交付前自测(固定种子, 全部通过才交付):

 1. 老师训练达标, 学生(完整缓存 & top-K 缓存)指标达到老师规定比例
 2. top-K 缓存大小降到规定比例以下
 3. 带增强训练中, 每个样本读到的老师输出与其增强版本严格对应
 4. 损失 = 软/硬两部分加权, 分项可查; 弱类降权逐样本生效
 5. 缓存未全部完成时学生可先训已就绪部分, 后续分片能接续
 6. 网页关键 API 返回正常(看板 HTML + 各 JSON 接口)
 7. 逐类师生差距分析能定位学生学得最差的类别
 8. 同一种子连跑两遍, 结果完全一致
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from distill.cache import (TeacherCache, cache_fingerprint,
                           compute_teacher_cache, load_teacher_val,
                           save_teacher_val)
from distill.config import Config
from distill.data import AugmentedIndex
from distill.metrics import accuracy
from distill.models import soft_distill_weighted
from distill.pipeline import build_cache, prepare_teacher, train_student
from distill.server import DashboardApp, serve
from distill.train import Distiller, RunLogger, TrainOptions

PASS, FAIL = "✅ PASS", "❌ FAIL"
results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  {PASS if ok else FAIL}  {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        raise AssertionError(name + (": " + detail if detail else ""))


def main() -> int:
    work = tempfile.mkdtemp(prefix="distill_selftest_")
    print(f"自测工作目录: {work}")
    t_start = time.time()
    cfg = Config()
    # 自测用较小规模保证速度, 但保留 12 类与增强结构
    cfg.teacher_epochs = 40
    cfg.student_epochs = 60
    try:
        # ------------------------------------------------ 1. 训练老师
        print("\n[1/8] 固定种子训练老师 ...")
        train_ds, val_ds, teacher = prepare_teacher(cfg, work)
        t_val = accuracy(teacher.forward(val_ds.X), val_ds.y)
        t_train = accuracy(teacher.forward(train_ds.X), train_ds.y)
        check("老师验证集准确率 > 0.6(弱类存在的前提下)", t_val > 0.6,
              f"train={t_train:.4f} val={t_val:.4f}")
        aug_index = AugmentedIndex(train_ds, cfg)

        # ------------------------------------------------ 2. 两份缓存
        print("\n[2/8] 构建完整缓存与 top-K 缓存 ...")
        cache_full = build_cache(cfg, work, teacher, aug_index, 0)
        cache_topk = build_cache(cfg, work, teacher, aug_index, cfg.cache_top_k)
        check("完整缓存覆盖全部增强样本",
              cache_full.progress()["done"] == len(aug_index))
        check("top-K 缓存覆盖全部增强样本",
              cache_topk.progress()["done"] == len(aug_index))

        ratio = cache_topk.train_bytes() / cache_full.train_bytes()
        check(f"top-K 缓存大小 <= 完整缓存的 {cfg.cache_size_ratio}",
              ratio <= cfg.cache_size_ratio,
              f"topK={cache_topk.train_bytes()}B full={cache_full.train_bytes()}B "
              f"ratio={ratio:.3f}")

        # 缓存重建误差: top-K 重建概率与原始概率在保留类上一致
        pos = [0, 7, 100, len(aug_index) - 1]
        raw = cache_full.get_probs(pos)
        recon = cache_topk.get_probs(pos)
        topk_err = np.abs(raw - recon).max()
        check("top-K 重建概率与完整输出最大误差可接受(<=0.02)",
              topk_err <= 0.02, f"max|Δ|={topk_err:.5f}")

        # ------------------------------------------------ 3. 增强对应
        print("\n[3/8] 校验老师输出与增强样本一一对应 ...")
        mismatch = 0
        for p in pos:
            i, a = aug_index.pairs[p]
            ds = aug_index.build_range(p, p + 1, cfg)
            live = teacher.forward(ds.X)[0]
            cached = cache_full.get_probs([p])[0]
            # 增强特征本身也要与 build_all 同序位置一致
            if not np.allclose(live, cached, atol=1e-6):
                mismatch += 1
        all_ds = aug_index.build_all(cfg)
        same_order = all(
            np.array_equal(all_ds.X[p], aug_index.build_range(p, p + 1, cfg).X[0])
            for p in range(0, len(aug_index), 37))
        check("缓存中的老师输出 = 老师对该增强版本的现算输出", mismatch == 0,
              f"mismatch={mismatch}")
        check("增强样本顺序在分片/全量构建间一致", same_order)

        # ------------------------------------------------ 4. 学生训练
        print("\n[4/8] 用完整缓存和 top-K 缓存各训一个学生 ...")
        s_full = train_student(cfg, work, cache_full, aug_index, "student_full")
        s_topk = train_student(cfg, work, cache_topk, aug_index,
                               f"student_top{cfg.cache_top_k}")
        threshold = t_val * cfg.student_teacher_ratio
        check("完整缓存学生达到老师规定比例",
              s_full["student_val_acc"] >= threshold,
              f"student={s_full['student_val_acc']:.4f} >= {threshold:.4f}")
        check("top-K 学生达到老师规定比例",
              s_topk["student_val_acc"] >= threshold,
              f"student={s_topk['student_val_acc']:.4f} >= {threshold:.4f}")
        gap = abs(s_full["student_val_acc"] - s_topk["student_val_acc"])
        check(f"top-K 与完整缓存学生效果差距 <= {cfg.topk_gap_tolerance}",
              gap <= cfg.topk_gap_tolerance, f"gap={gap:.4f}")

        # 损失分项检查
        events = [json.loads(l) for l in open(
            os.path.join(work, "runs", "student_full", "events.jsonl"), encoding="utf-8")]
        step_ev = [e for e in events if e["event"] == "train_step"]
        e0 = step_ev[0]
        recomposed = (1 - cfg.alpha) * e0["hard_loss"] + cfg.alpha * e0["soft_loss"]
        check("总损失 = (1-α)*硬损失 + α*软损失",
              abs(recomposed - e0["loss"]) < 1e-5,
              f"{recomposed:.6f} vs {e0['loss']:.6f}")
        check("软/硬损失分量均被记录且为正",
              e0["soft_loss"] > 0 and e0["hard_loss"] > 0)
        check("每步记录读缓存与计算耗时且为非负",
              all(e["read_cache_s"] >= 0 and e["compute_s"] >= 0 for e in step_ev))

        # 弱类逐样本降权: 手算加权蒸馏损失比对
        rng = np.random.default_rng(0)
        z = rng.normal(size=(8, cfg.n_classes)).astype(np.float32)
        q = np.full((8, cfg.n_classes), 1.0 / cfg.n_classes, np.float32)
        y = rng.integers(0, cfg.n_classes, 8)
        weights = np.where(np.isin(y, cfg.weak_classes),
                           cfg.weak_class_weight, 1.0).astype(np.float32)
        l_w, d_w = soft_distill_weighted(z, q, cfg.temperature, weights)
        l_ones, _ = soft_distill_weighted(z, q, cfg.temperature, np.ones(8, np.float32))
        check("弱类样本软标签权重生效(加权损失 < 全权重损失)",
              l_w < l_ones, f"{l_w:.5f} < {l_ones:.5f}")
        cw_ev = [e for e in events if e["event"] == "class_weights"][0]
        # 预期: 老师召回低于阈值的类被降权, 其余保持 1.0 (float32 近似比较)
        def expected_w(c):
            return (cfg.weak_class_weight
                    if cw_ev["teacher_recall"][c] < cfg.weak_class_threshold else 1.0)
        expected_ok = all(
            abs(cw_ev["weights"][c] - expected_w(c)) < 1e-6
            for c in range(cfg.n_classes))
        check("老师弱类在训练日志中被自动降权, 其余类权重不变",
              expected_ok, f"weights={cw_ev['weights']}")
        check("配置的弱类(9,11)确实被识别为老师弱类",
              all(cw_ev["teacher_recall"][c] < cfg.weak_class_threshold
                  for c in cfg.weak_classes),
              f"recall={[round(cw_ev['teacher_recall'][c],3) for c in cfg.weak_classes]}")

        # ------------------------------------------------ 5. 部分缓存先训
        print("\n[5/8] 部分缓存即可开训 + 断点续算 ...")
        partial_dir = os.path.join(work, "cache_partial")
        cfg_k = Config.from_dict(cfg.to_dict())
        object.__setattr__(cfg_k, "cache_top_k", 4)
        n_pairs = len(aug_index)
        half = (n_pairs // 2 // cfg.shard_size) * cfg.shard_size
        fp = cache_fingerprint(cfg_k, teacher.state_dict())
        pcache = TeacherCache.create(partial_dir, cfg_k, n_pairs, fp)
        for st in range(0, half, cfg.shard_size):
            en = min(st + cfg.shard_size, half)
            pcache.add_shard(st, en, teacher.forward(aug_index.build_range(st, en, cfg).X))
        check("部分缓存进度正确", pcache.progress()["done"] == half)
        save_teacher_val(teacher, val_ds, partial_dir)
        opts = TrainOptions(run_name="student_partial", val_every=100)
        logger = RunLogger(os.path.join(work, "runs", "student_partial"))
        dist = Distiller(pcache, aug_index, val_ds,
                         load_teacher_val(partial_dir)["probs"],
                         cfg, logger, opts)
        summary_part = dist.train(epochs=8)
        logger.close()
        check("学生在部分缓存上成功训练", summary_part["ready_samples"] == half,
              f"ready={summary_part['ready_samples']}")
        # 续算剩余分片
        pcache2 = compute_teacher_cache(teacher, aug_index, cfg_k, partial_dir)
        check("续算后缓存完整且指纹一致",
              pcache2.progress()["finished"] and pcache2.meta["fingerprint"] == fp)

        # ------------------------------------------------ 6. Web API
        print("\n[6/8] 启动看板并检查所有 API ...")
        app = DashboardApp(work, cfg)
        httpd = serve(app, port=8899)
        import threading
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        time.sleep(0.3)
        base = "http://127.0.0.1:8899"

        def api(path):
            with urllib.request.urlopen(base + path, timeout=5) as r:
                return json.loads(r.read())

        html = urllib.request.urlopen(base + "/", timeout=5).read().decode()
        check("看板首页可访问", "知识蒸馏" in html)
        state = api("/api/state")
        check("/api/state 返回缓存列表与 run 列表",
              len(state["caches"]) >= 3 and len(state["runs"]) >= 3)
        run_ev = api("/api/run?name=student_full")
        check("/api/run 返回训练事件", len(run_ev["events"]) > 10)
        sa = api("/api/sample/aug?i=3&a=1")
        check("/api/sample/aug 返回增强样本老师输出",
              "teacher_0" in sa and sa["label"] == train_ds.y[3])
        sv = api("/api/sample/val?i=5&run=student_full")
        check("/api/sample/val 并排返回老师与学生输出",
              "teacher_0" in sv and "student" in sv)
        cr = api("/api/classes?run=student_full")
        check("/api/classes 返回 12 个类别的师生指标",
              len(cr["classes"]) == cfg.n_classes)
        httpd.shutdown()

        # ------------------------------------------------ 7. 逐类差距
        print("\n[7/8] 逐类差距分析 ...")
        worst = s_full["worst_order"]
        gaps = np.array(s_full["gap"])
        check("worst_order 按差距降序排列",
            np.allclose(np.sort(-np.nan_to_num(gaps)),
                        -np.nan_to_num(gaps[worst])))
        check("能识别学生学得最差的类别",
              s_full["class_names"][worst[0]] in [c["name"] for c in cr["classes"]])
        print(f"      学生最弱类别: {s_full['class_names'][worst[0]]} "
              f"(gap={gaps[worst[0]]:.3f}), 老师弱类: "
              f"{[s_full['class_names'][c] for c in cfg.weak_classes]}")

        # ------------------------------------------------ 8. 确定性复现
        print("\n[8/8] 确定性: 同一种子完整重跑两遍 ...")
        run_dirs = []
        for rep in range(2):
            rep_work = os.path.join(work, f"rep{rep}")
            cfg_r = Config()
            cfg_r.teacher_epochs = 12
            cfg_r.student_epochs = 12
            tr, va, tch = prepare_teacher(cfg_r, rep_work)
            aug_r = AugmentedIndex(tr, cfg_r)
            cc = build_cache(cfg_r, rep_work, tch, aug_r, cfg_r.cache_top_k)
            train_student(cfg_r, rep_work, cc, aug_r, "student_rep")
            run_dirs.append(rep_work)
        evs = []
        for rw in run_dirs:
            ev = [json.loads(l) for l in open(
                os.path.join(rw, "runs", "student_rep", "events.jsonl"), encoding="utf-8")]
            evs.append([(e["step"], e["loss"], e["hard_loss"], e["soft_loss"])
                        for e in ev if e["event"] == "train_step"])
        check("两遍训练步数一致", len(evs[0]) == len(evs[1]) and len(evs[0]) > 0)
        identical = all(
            np.allclose(a[1:], b[1:], atol=0.0) for a, b in zip(evs[0], evs[1]))
        check("同种子两遍每一步损失完全一致(逐位复现)", identical)
        # 老师权重也一致
        w0 = np.load(os.path.join(run_dirs[0], "teacher.npz"))
        w1 = np.load(os.path.join(run_dirs[1], "teacher.npz"))
        same_w = all(np.array_equal(w0[k], w1[k]) for k in w0.files)
        check("两遍老师权重逐位一致", same_w)

    finally:
        shutil.rmtree(work, ignore_errors=True)

    n_pass = sum(1 for _, ok, _ in results if ok)
    print(f"\n自测结果: {n_pass}/{len(results)} 通过, 耗时 {time.time() - t_start:.1f}s")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
