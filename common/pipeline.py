"""Pipeline huấn luyện chung (Bước C, REVISION_NOTES §2 + D20) cho 6 biến thể DQN trong 7 môi trường.

Một lần chạy = (môi trường, thuật toán, seed train, số bệnh nhân). Iteration training:
  Gen 1 : dữ liệu = queue log 1 ngày do Random sinh với seed datagen_seed(seed, 0)
  Gen g : khởi tạo từ model cuối Gen g-1, dữ liệu = queue log 1 ngày do model cuối Gen g-1 sinh với datagen_seed(seed, g-1)
  Mỗi generation: lưu checkpoint mỗi `ckpt_every` episode -> đánh giá trên 3 ngày VALIDATION -> checkpoint tốt nhất
  = model cuối của generation -> đánh giá trên 10 ngày TEST (chỉ để báo cáo, không dùng để chọn).
  Chạy đủ mọi generation trong lịch (ngân sách cố định); model cuối cùng = generation có LoS validation tốt nhất.
Seed test / validation / sinh dữ liệu tách rời (common/experiment_seeds.py) -> không rò rỉ (R2-4).

Mỗi generation bắt đầu bằng agent MỚI nạp trọng số model cuối của generation trước (replay buffer + optimizer làm
mới), và RNG được đặt lại theo (seed, gen) -> chạy tiếp sau khi bị ngắt cho kết quả giống hệt chạy liền một mạch.

Kết quả: results/<env>/<algo>/N<num_patients>/seed_<k>/
  config.json      cấu hình đầy đủ (lịch generation, seed, phiên bản code)
  progress.json    trạng thái từng generation (để chạy tiếp) + tóm tắt
  data/            queue log từng generation (+ file thời điểm đến)
  models/          checkpoint gen{g}_ep{e}.pth, gen{g}_final.pth, final.pth
  validation.csv   gen, episode, val_mean_los, LoS từng ngày validation
  test.csv         gen, is_final, day_seed, mean_los (mỗi ngày test một dòng)
  test_los_gen{g}.npy  LoS từng bệnh nhân [10 ngày × N] của model cuối generation g (kiểm định cặp)
  test_los_final.npy   = test_los_gen{Best Gen}.npy
  train_gen{g}.csv episode, score, eps, mean_loss (đường cong huấn luyện, Fig.7)
"""
import csv
import json
import os
import random
import shutil
import subprocess
import time
from typing import Optional

import numpy as np
import torch

from common import experiment_seeds as ES
from common import registry as R
from common.utils import TRAIN_CONFIGS

PIPELINE_VERSION = 1


DATA_MODES = ("iterative", "fixed")
# khoá config thêm sau này + giá trị mặc định -> thư mục kết quả tạo bằng code cũ vẫn chạy tiếp được
CONFIG_DEFAULTS = {"state_mode": "base", "expert": None, "masking": True}
CLOSED_DAYS_PER_GEN = 1000   # D23: generation g dùng các ngày huấn luyện [(g-1)·1000, g·1000)


def run_dir(env_key, algo, train_seed, num_patients, out_root="results", data_mode="iterative",
            training_mode="open_loop", state_mode="base", expert=None, masking=True):
    """data_mode="fixed" (ablation R2-4) -> <algo>_FixedData; training_mode="closed_loop" (D23) -> <algo>_ClosedLoop;
    state_mode="meanfield" (D35 phương án 1) -> thêm hậu tố _MeanField; masking=False (D50) -> _NoMask."""
    name = algo + ("_FixedData" if data_mode == "fixed" else "") + {"closed_loop": "_ClosedLoop",
                                                                    "closed_loop_ibr": "_ClosedLoopIBR"}.get(training_mode, "")
    name += "_MeanField" if state_mode == "meanfield" else ""
    name += f"_DQfD{expert}" if expert else ""
    name += "" if masking else "_NoMask"
    return os.path.join(out_root, env_key, name, f"N{num_patients}", f"seed_{train_seed}")


SCHEDULES = {
    # D24 tinh chỉnh vòng kín (chọn trên validation):
    "table3": None,                                          # C0/C1: lịch Table 3 (lr giảm dần, ε đặt lại mỗi gen)
    "smooth": {"lr": 1e-4, "eps_start": 1.0, "eps_end": 0.05},   # C2: lr cố định, ε giảm liền mạch, không đặt lại
    "smooth_low": {"lr": 1e-4, "eps_start": 0.3, "eps_end": 0.05},  # C3: như C2, khám phá ít hơn
    # D35 phương án 2 (phản ứng tốt nhất lặp): số BN mỗi gen như Table 3, lr 1e-4; ε = ε của policy ĐIỀU KHIỂN cố định
    # π_{g−1} ở gen ≥ 2 (gen 1 điều khiển bằng Random)
    "ibr": {"lr": 1e-4, "eps_start": 0.1, "eps_end": 0.1},
    # D35 phương án 3 (DQfD): một lần chạy liền như C4, nhưng khởi đầu từ model đã học trước theo chuyên gia -> ε nhỏ
    "dqfd": {"lr": 1e-4, "eps_start": 0.1, "eps_end": 0.01, "single": True},
    # C4: như C3 nhưng MỘT lần chạy liền (1 "generation" = toàn bộ ngân sách): không quay về checkpoint tốt nhất,
    # không làm mới replay buffer / optimizer giữa các đoạn; vẫn checkpoint mỗi ckpt_every và chọn trên validation
    "continuous": {"lr": 1e-4, "eps_start": 0.3, "eps_end": 0.05, "single": True},
}


def gen_schedule(env_key, algo, episodes_scale=1.0, schedule="table3"):
    """Lịch generation. "table3" = TRAIN_CONFIGS của main_*; "smooth"/"smooth_low" giữ NGUYÊN số episode từng
    generation (cùng ngân sách, cùng mốc checkpoint) nhưng lr cố định và ε giảm hình học liền mạch trên toàn bộ ngân
    sách từ eps_start tới eps_end (gen sau tiếp nối ε của gen trước, không đặt lại)."""
    assert schedule in SCHEDULES, f"schedule phải là {list(SCHEDULES)}"
    legacy = R.get_spec(env_key).legacy_prefix + algo
    cfg = TRAIN_CONFIGS[legacy]
    out = []
    for g in sorted(cfg):
        c = cfg[g]
        out.append({"gen": int(g), "episodes": max(1, int(round(c["episodes"] * episodes_scale))),
                    "lr": float(c["lr"]), "eps_start": float(c["eps_start"]), "eps_end": float(c["eps_end"]),
                    "eps_decay": float(c["eps_decay"]), "description": c.get("description", "")})
    sp = SCHEDULES[schedule]
    if sp is not None:
        total = sum(x["episodes"] for x in out)
        decay = (sp["eps_end"] / sp["eps_start"]) ** (1.0 / total)
        done = 0
        for x in out:
            x.update({"lr": sp["lr"], "eps_start": max(sp["eps_end"], sp["eps_start"] * decay ** done),
                      "eps_end": sp["eps_end"], "eps_decay": decay, "description": f"{schedule} gen {x['gen']}"})
            done += x["episodes"]
        if sp.get("single"):
            out = [{**out[0], "gen": 1, "episodes": total, "description": f"{schedule}: one continuous run"}]
    return out


def _seed_all(s):
    random.seed(s)
    np.random.seed(s % (2 ** 32))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _git_commit():
    """Mã commit của code đang chạy: từ git, hoặc từ file GIT_COMMIT do make_kaggle_zip.py ghi vào gói zip."""
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                           cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
        if c:
            return c
    except Exception:
        pass
    f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "GIT_COMMIT")
    return open(f, encoding="utf-8").read().strip() if os.path.exists(f) else ""


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _append_csv(path, header, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)


def _drop_csv_rows(path, gen):
    """Xoá các dòng của một generation dang dở (khi chạy lại generation đó)."""
    if not os.path.exists(path):
        return
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    keep = [rows[0]] + [r for r in rows[1:] if r and r[0] != str(gen)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(keep)


def _make_agent_isolated(env_key, algo, train_seed, weights=None, state_mode="base"):
    """Tạo agent (constructor đặt lại RNG toàn cục) mà không làm lệch RNG của vòng huấn luyện."""
    st = R._get_rng_state()
    try:
        ag = R.make_agent(env_key, algo, seed=train_seed, state_mode=state_mode)
        if weights:
            ag.load(weights)
    finally:
        R._set_rng_state(st)
    return ag


def _is_rainbow(agent):
    from agents.rainbow_agent import RainbowAgent
    return isinstance(agent, RainbowAgent)


def train_generation(env, agent, sched, max_steps, ckpt_every, ckpt_dir, log_path, on_ckpt, verbose=True):
    """Vòng huấn luyện 1 generation (giống main_*): masked ε-greedy, ε giảm theo episode, Rainbow không dùng ε."""
    for pg in agent.optimizer.param_groups:
        pg["lr"] = sched["lr"]
    use_eps = not _is_rainbow(agent)
    eps = sched["eps_start"]
    rows, scores, losses = [], [], []
    n = sched["episodes"]
    t0 = time.time()
    for ep in range(1, n + 1):
        state = env.reset()
        score, ep_losses = 0.0, []
        for _ in range(max_steps):
            mask = env.get_action_mask()
            action = agent.act(state, mask, eps if use_eps else 0.0)
            next_state, reward, done = env.step(action)
            loss = agent.step(state, action, reward, next_state, done, env.get_action_mask())
            if loss is not None:
                ep_losses.append(float(loss))
            state = next_state
            score += reward
            if done:
                break
        scores.append(score)
        losses.extend(ep_losses)
        rows.append([ep, f"{score:.4f}", f"{eps:.5f}", f"{np.mean(ep_losses):.5f}" if ep_losses else ""])
        if use_eps:
            eps = max(sched["eps_end"], eps * sched["eps_decay"])
        if ep % ckpt_every == 0 or ep == n:
            path = os.path.join(ckpt_dir, f"gen{sched['gen']}_ep{ep}.pth")
            agent.save(path)
            _append_csv(log_path, ["episode", "score", "eps", "mean_loss"], rows)
            rows = []
            if verbose:
                print(f"    ep {ep}/{n} | điểm TB 100 ep {np.mean(scores[-100:]):.2f} | eps {eps:.3f} | "
                      f"{(time.time() - t0) / 60:.1f} phút")
            on_ckpt(ep, path)
    return scores, losses


def run_training(env_key: str, algo: str, train_seed: int, num_patients: int = 200, out_root: str = "results",
                 ckpt_every: int = 1000, episodes_scale: float = 1.0, val_seeds=None, test_seeds=None,
                 keep_checkpoints: bool = True, max_gens: Optional[int] = None, verbose: bool = True,
                 data_mode: str = "iterative", reward_mode: str = "paper", training_mode: str = "open_loop",
                 schedule: str = "table3", state_mode: str = "base", expert: Optional[str] = None,
                 masking: bool = True) -> dict:
    """data_mode: "iterative" = iteration training (Gen g học trên queue log do model cuối Gen g-1 sinh ra);
    "fixed" = ablation R2-4: CÙNG lịch, khởi tạo, chọn checkpoint/generation, chỉ khác là MỌI generation học trên
    queue log Random của Gen 1 (ngân sách huấn luyện bằng nhau)."""
    assert data_mode in DATA_MODES, data_mode
    assert reward_mode in ("paper", "time"), reward_mode
    assert reward_mode == "paper" or env_key in ("unlimited", "dynamic"), "reward 'time' (D22) mới có ở unlimited / dynamic"
    assert training_mode in ("open_loop", "closed_loop", "closed_loop_ibr"), training_mode
    closed = training_mode in ("closed_loop", "closed_loop_ibr")
    ibr = training_mode == "closed_loop_ibr"
    assert (schedule == "ibr") == ibr, "chế độ closed_loop_ibr đi cùng lịch 'ibr' (và ngược lại)"
    if expert is not None or schedule == "dqfd":
        assert expert in ("FixedOrder", "LabFirstGreedy") and schedule == "dqfd" and training_mode == "closed_loop" \
            and algo in R.LEARNING_ALGOS and env_key in R.ENVS, \
            "DQfD (D35 phương án 3, D44, D48): biến thể DQN, vòng kín, lịch 'dqfd'"
    if not masking:
        assert training_mode == "closed_loop" and expert is None and state_mode == "base", \
            "D50: ablation không masking chỉ cho vòng kín thường (không chuyên gia, không mean-field)"
    if state_mode != "base":
        assert closed, "state mean-field chỉ có trong simulator -> chỉ dùng với vòng kín"
    if closed:
        assert data_mode == "iterative" and reward_mode == "paper", "vòng kín tự dùng reward thời gian thực, không queue log"
    assert algo in R.LEARNING_ALGOS, f"pipeline chỉ dành cho {R.LEARNING_ALGOS}"
    val_seeds = list(ES.VALIDATION_SEEDS if val_seeds is None else val_seeds)
    test_seeds = list(ES.TEST_SEEDS if test_seeds is None else test_seeds)
    assert not set(val_seeds) & set(test_seeds), "seed validation trùng seed test"
    spec = R.get_spec(env_key)

    def _eval(path, seeds):
        """Đánh giá một checkpoint; không masking (D50): policy đề xuất không mask, đếm tỉ lệ vi phạm luật."""
        ag = _make_agent_isolated(env_key, algo, train_seed, path, state_mode)
        if masking:
            return R.evaluate_on_days(env_key, ag, seeds, num_patients), None
        from common.closed_loop import UnmaskedPolicy
        up = UnmaskedPolicy(ag)
        return R.evaluate_on_days(env_key, up, seeds, num_patients), up.invalid_rate

    sched = gen_schedule(env_key, algo, episodes_scale, schedule)
    if max_gens is not None:
        sched = sched[:max_gens]

    d = run_dir(env_key, algo, train_seed, num_patients, out_root, data_mode, training_mode, state_mode, expert, masking)
    data_dir, model_dir = os.path.join(d, "data"), os.path.join(d, "models")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    config = {"pipeline_version": PIPELINE_VERSION, "env": env_key, "algo": algo, "data_mode": data_mode, "reward_mode": "time_closed_loop" if closed else reward_mode,
              "training_mode": training_mode, "schedule_name": schedule, "state_mode": state_mode, "expert": expert,
              "masking": masking, "train_seed": train_seed,
              "num_patients": num_patients, "ckpt_every": ckpt_every, "episodes_scale": episodes_scale,
              "max_steps": spec.max_steps, "schedule": sched, "validation_seeds": val_seeds, "test_seeds": test_seeds,
              "datagen_seeds": ([] if closed else
                                [ES.datagen_seed(train_seed, g["gen"] - 1) for g in sched] if data_mode == "iterative"
                                else [ES.datagen_seed(train_seed, 0)]),
              "train_day_seeds": ({str(g["gen"]): ES.train_day_seed(train_seed, (g["gen"] - 1) * CLOSED_DAYS_PER_GEN)
                                   for g in sched} if closed else {}),
              "selection": "checkpoint & generation by mean validation LoS; test used only for reporting"}
    cfg_path, prog_path = os.path.join(d, "config.json"), os.path.join(d, "progress.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            old = json.load(f)
        old_cmp = {k: v for k, v in old.items() if k not in ("git_commit", "created")}
        for k, v in CONFIG_DEFAULTS.items():          # tương thích ngược: config cũ thiếu khoá mới = giá trị mặc định
            old_cmp.setdefault(k, v)
        if old_cmp != json.loads(json.dumps(config)):
            raise RuntimeError(f"{cfg_path} có cấu hình khác lần chạy này — đổi out_root hoặc xoá thư mục cũ")
    else:
        _write_json(cfg_path, {**config, "git_commit": _git_commit(), "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    progress = {"gens": {}}
    if os.path.exists(prog_path):
        with open(prog_path, encoding="utf-8") as f:
            progress = json.load(f)

    val_csv, test_csv = os.path.join(d, "validation.csv"), os.path.join(d, "test.csv")
    prev_final = None
    carried_memory = None          # phương án 2: replay gộp của mọi gen trước (giữ trong bộ nhớ khi chạy liền)
    for s in sched:
        g = s["gen"]
        data_path = os.path.join(data_dir, f"queue_log_gen{g - 1 if data_mode == 'iterative' else 0}.csv")
        info = progress["gens"].get(str(g))
        if info and info.get("status") == "done":
            prev_final = os.path.join(model_dir, f"gen{g}_final.pth")
            if verbose:
                print(f"[{env_key}/{algo}/seed {train_seed}] Gen {g}: đã xong (val {info['val_los']:.2f}) -> bỏ qua")
            continue
        # generation dang dở -> làm lại từ đầu
        for f_ in os.listdir(model_dir):
            if f_.startswith(f"gen{g}_"):
                os.remove(os.path.join(model_dir, f_))
        for p in (val_csv, test_csv):
            _drop_csv_rows(p, g)
        log_path = os.path.join(d, f"train_gen{g}.csv")
        if os.path.exists(log_path):
            os.remove(log_path)

        # 1. dữ liệu cho generation này
        if not closed and not os.path.exists(data_path):
            src = None if g == 1 else _make_agent_isolated(env_key, algo, train_seed, prev_final, state_mode)
            R.simulate_day(env_key, src, ES.datagen_seed(train_seed, g - 1), num_patients, queue_log_path=data_path)
        t_gen = time.time()
        if verbose:
            print(f"[{env_key}/{algo}/seed {train_seed}] Gen {g}: {s['episodes']} episode, lr {s['lr']}, "
                  f"eps {s['eps_start']}->{s['eps_end']}, dữ liệu "
                  f"{'vòng kín (simulator)' if closed else os.path.basename(data_path)}")

        # 2. huấn luyện (agent mới + trọng số generation trước; RNG theo (seed, gen))
        _seed_all(train_seed * 1000 + g)
        agent = R.make_agent(env_key, algo, seed=train_seed, state_mode=state_mode)
        if prev_final:
            agent.load(prev_final)
        _seed_all(train_seed * 1000 + g)
        if expert is not None:          # D35 phương án 3: DQfD — sinh dữ liệu chuyên gia, học trước, rồi tương tác
            from agents import dqfd_agent as DQ
            from common.closed_loop import HeuristicBehavior, train_generation_closed
            agent = DQ.make_dqfd_agent(env_key, algo, seed=train_seed)
            real_mem, agent.memory = agent.memory, agent.demo
            train_generation_closed(agent, {**s, "episodes": DQ.DEMO_DAYS * num_patients}, num_patients,
                                    ES.demo_day_seed, ckpt_every, model_dir, log_path, None, verbose=False,
                                    env_key=env_key, behavior=HeuristicBehavior(R.make_agent(env_key, expert)),
                                    learn=False)
            agent.memory = real_mem
            _seed_all(train_seed * 1000 + g)
            hist = agent.pretrain(DQ.PRETRAIN_STEPS)
            _seed_all(train_seed * 1000 + g)
            if verbose:
                print(f"  DQfD: {len(agent.demo)} mẫu chuyên gia ({expert}, {DQ.DEMO_DAYS} ngày), học trước "
                      f"{DQ.PRETRAIN_STEPS} bước (TD {hist[-1][1]:.3f}, margin {hist[-1][2]:.3f})")
        if ibr:
            from common.closed_loop import FrozenBehavior, enlarge_replay, train_generation_closed

            def behavior_of(h):
                if h == 1:
                    return FrozenBehavior("random", 1.0)
                pol = _make_agent_isolated(env_key, algo, train_seed, os.path.join(model_dir, f"gen{h - 1}_final.pth"),
                                           state_mode)
                return FrozenBehavior(pol, sched[h - 1]["eps_start"])

            enlarge_replay(agent)
            if carried_memory is not None:
                agent.memory = carried_memory
            else:                       # chạy tiếp sau ngắt: tái tạo dữ liệu gen 1..g-1 (tất định, không học)
                for h in range(1, g):
                    oh = (h - 1) * CLOSED_DAYS_PER_GEN
                    train_generation_closed(agent, sched[h - 1], num_patients,
                                            lambda i, oh=oh: ES.train_day_seed(train_seed, oh + i), ckpt_every,
                                            model_dir, log_path, None, verbose=False, env_key=env_key,
                                            behavior=behavior_of(h), learn=False)
                if verbose and g > 1:
                    print(f"  tái tạo dữ liệu gen 1..{g - 1}: {len(agent.memory)} mẫu")
            _seed_all(train_seed * 1000 + g)
            ibr_behavior = behavior_of(g)
        if not closed:
            env = R.make_env(env_key, data_path)
            env.reward_mode = reward_mode
        cands = []

        def on_ckpt(ep, path):
            ev, inv = _eval(path, val_seeds)
            cands.append((ev["mean_los"], ep, path))
            if inv is not None:
                _append_csv(os.path.join(d, "validation_invalid.csv"), ["gen", "episode", "val_invalid_rate"],
                            [[g, ep, f"{inv:.6f}"]])
            _append_csv(val_csv, ["gen", "episode", "val_mean_los"] + [f"val_{x}" for x in val_seeds],
                        [[g, ep, f"{ev['mean_los']:.4f}"] + [f"{x:.4f}" for x in ev["day_means"]]])
            if verbose:
                print(f"      checkpoint ep {ep}: LoS validation {ev['mean_los']:.2f}")

        if expert is not None:          # checkpoint 0 = model sau học trước (chỉ bắt chước) -> cũng là ứng viên
            p0 = os.path.join(model_dir, f"gen{g}_ep0.pth")
            agent.save(p0)
            on_ckpt(0, p0)
        if closed:
            from common.closed_loop import train_generation_closed
            off = (g - 1) * CLOSED_DAYS_PER_GEN
            n_days = train_generation_closed(agent, s, num_patients, lambda i: ES.train_day_seed(train_seed, off + i),
                                             ckpt_every, model_dir, log_path, on_ckpt, use_eps=not _is_rainbow(agent),
                                             verbose=verbose, env_key=env_key,
                                             behavior=ibr_behavior if ibr else None, masking=masking)
            assert n_days <= CLOSED_DAYS_PER_GEN
            if ibr:
                carried_memory = agent.memory
        else:
            scores, losses = train_generation(env, agent, s, spec.max_steps, ckpt_every, model_dir, log_path, on_ckpt,
                                              verbose)
        train_min = (time.time() - t_gen) / 60
        best_los, best_ep, best_path = min(cands, key=lambda x: (x[0], x[1]))
        final_path = os.path.join(model_dir, f"gen{g}_final.pth")
        shutil.copyfile(best_path, final_path)
        last_los, last_ep, last_path = max(cands, key=lambda x: x[1])      # D48: checkpoint cuối (không qua chọn)
        shutil.copyfile(last_path, os.path.join(model_dir, f"gen{g}_last.pth"))
        if not keep_checkpoints:
            for _, _, p in cands:
                os.remove(p)

        # 3. đánh giá test (chỉ báo cáo)
        ev, inv_test = _eval(final_path, test_seeds)
        np.save(os.path.join(d, f"test_los_gen{g}.npy"), ev["los"])
        _append_csv(test_csv, ["gen", "is_final", "day_seed", "mean_los"],
                    [[g, 0, sd, f"{m:.4f}"] for sd, m in zip(test_seeds, ev["day_means"])])
        progress["gens"][str(g)] = {"status": "done", "data_file": "closed_loop" if closed else os.path.basename(data_path),
                                    "best_episode": best_ep, "val_los": best_los,
                                    "test_los": ev["mean_los"], "last_episode": last_ep, "last_val_los": last_los,
                                    **({} if inv_test is None else {"test_invalid_rate": inv_test}),
                                    "train_minutes": round(train_min, 2),
                                    "total_minutes": round((time.time() - t_gen) / 60, 2)}
        _write_json(prog_path, progress)
        prev_final = final_path
        if verbose:
            print(f"  Gen {g} xong: ep {best_ep} | val {best_los:.2f} | test {ev['mean_los']:.2f} | "
                  f"{(time.time() - t_gen) / 60:.1f} phút")

    # 4. model cuối = generation có LoS validation tốt nhất
    done = {int(k): v for k, v in progress["gens"].items() if v.get("status") == "done" and int(k) <= sched[-1]["gen"]}
    best_gen = min(done, key=lambda k: (done[k]["val_los"], k))
    shutil.copyfile(os.path.join(model_dir, f"gen{best_gen}_final.pth"), os.path.join(model_dir, "final.pth"))
    # cùng tên file với baseline (common/baseline_runner.py) để tổng hợp / kiểm định cặp
    shutil.copyfile(os.path.join(d, f"test_los_gen{best_gen}.npy"), os.path.join(d, "test_los_final.npy"))
    with open(test_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f)][1:]
    if not any(r[1] == "1" for r in rows):
        _append_csv(test_csv, ["gen", "is_final", "day_seed", "mean_los"],
                    [[best_gen, 1, r[2], r[3]] for r in rows if r[0] == str(best_gen)])
    progress["final"] = {"best_gen": best_gen, "val_los": done[best_gen]["val_los"],
                         "test_los": done[best_gen]["test_los"]}
    if "test_invalid_rate" in done[best_gen]:
        progress["final"]["test_invalid_rate"] = done[best_gen]["test_invalid_rate"]
    # D48: model cuối cùng của quá trình huấn luyện (checkpoint cuối của generation cuối) — không qua bước chọn trên
    # validation; báo cáo song song để kiểm tra kết quả không phụ thuộc việc chọn checkpoint
    g_last = max(done)
    if "last_val_los" in done[g_last]:
        ev_last, inv_last = _eval(os.path.join(model_dir, f"gen{g_last}_last.pth"), test_seeds)
        np.save(os.path.join(d, "test_los_last.npy"), ev_last["los"])
        progress["final"].update({"last_gen": g_last, "last_episode": done[g_last]["last_episode"],
                                  "last_val_los": done[g_last]["last_val_los"], "last_test_los": ev_last["mean_los"]})
        if inv_last is not None:
            progress["final"]["last_test_invalid_rate"] = inv_last
    _write_json(prog_path, progress)
    if verbose:
        print(f"[{env_key}/{algo}/seed {train_seed}] XONG: Best Gen {best_gen} | val {done[best_gen]['val_los']:.2f} "
              f"| test {done[best_gen]['test_los']:.2f}")
    return progress
