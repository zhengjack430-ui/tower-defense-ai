# -*- coding: utf-8 -*-
"""
极简 2D 塔防 —— 三塔种 / 数据可视化 / 对照实验版（Stage 6）

在 Stage 5（金钱 / 双塔种 / Boss / Q-learning 调优）基础上增量扩展：
    1. 新增第三种塔「速射塔」(70，低伤/小射程/0.35s 冷却，高频单体，紫色方块)
    2. 双 AI 三塔决策：规则 AI 按怪物类型 / Boss 血量 / 金币余额选塔并提前攒钱；
       Q-learning 状态与动作空间扩展到三塔、优先集火 Boss、抑制无效/浪费动作
    3. 可视化输出：纯 pygame 绘制并保存训练奖励曲线图、通关率变化曲线图（本地 PNG）
    4. 对照 / 消融 / 压力测试：规则 AI vs Q-learning；只造箭塔 vs 三塔搭配；
       不同学习率与 ε 衰减；高波次连续 Boss 压力测试（命令行 --experiment 触发）
    5. 代码清理：删除冗余调试痕迹，保证上百局训练无报错

保留：手动 / 规则 AI / Q-learning AI 三模式切换；纯几何渲染；无外部资源。
手动模式：左键建塔，数字键 1/2/3 切换箭塔/重炮塔/速射塔，A 键或右上角按钮切换模式。

改 CONFIG 即可换地图、调数值；扩展点见文件末尾注释。
"""

import os
import sys
import random
import pygame

# ==================== 配置区（改这里就行） ====================
CONFIG = {
    # --- 地图 ---
    "cols": 20,           # 网格列数
    "rows": 15,           # 网格行数
    "cell": 40,           # 单格像素边长 -> 窗口 = cols*cell x rows*cell
    "fps": 60,            # 帧率

    # --- 怪物 ---
    "enemy": {
        "size": 22,           # 方块边长（像素）
        "speed": 1.6,         # 速度（像素/帧）
        "hp": 30,             # 第 1 波血量
        "hp_growth": 10,      # 每波增加的血量
        "damage": 1,          # 每只怪物抵达基地扣的基地血量
        "focus_boss": True,   # 塔在射程内优先集火 Boss（无 Boss 时行为与旧版一致）
    },

    # --- 波次 ---
    "wave": {
        "count": 5,           # 第 1 波怪物数
        "count_growth": 2,    # 每波增加的怪物数
        "spawn_interval": 900,  # 波内出怪间隔（毫秒）
        "gap": 2000,          # 波与波之间的准备时间（毫秒）
    },

    # --- 金钱系统 ---
    "gold": {
        "start": 220,         # 开局初始金币
        "kill": 10,           # 击杀普通小怪返还金币
        "boss_mult": 2.5,     # 击杀 Boss 金币 = kill * boss_mult
    },

    # --- 防御塔（三种，独立造价与属性） ---
    "tower": {
        "size": 26,           # 方块边长（像素）
    },
    "towers": {
        "arrow": {            # 普通箭塔：中等伤害/范围，1.0s 冷却，单体
            "name": "Arrow", "cost": 50, "damage": 12,
            "range": 110, "cooldown": 1000, "splash": 0, "splash_damage": 0,
            "color": "tower_arrow",
        },
        "cannon": {           # 重炮塔：高伤害/大范围，2.0s 冷却，命中溅射
            "name": "Cannon", "cost": 90, "damage": 30,
            "range": 150, "cooldown": 2000, "splash": 60, "splash_damage": 18,
            "color": "tower_cannon",
        },
        "rapid": {            # 速射塔：低伤害/小范围，0.35s 冷却，高频单体
            "name": "Rapid", "cost": 70, "damage": 5,
            "range": 85, "cooldown": 350, "splash": 0, "splash_damage": 0,
            "color": "tower_rapid",
        },
    },
    "tower_order": ("arrow", "cannon", "rapid"),
    "default_tower": "arrow",

    # --- Boss 精英怪 ---
    "boss": {
        "every": 5,           # 每第 5 波末尾出场 1 只
        "hp_mult": 6,         # 血量为普通小怪的 6 倍
        "speed_mult": 0.8,    # 移速比普通小怪慢 20%
        "size": 32,           # 更大的深色方块
        "gold_mult": 2.5,     # 击杀金币 2.5 倍
        "base_damage_mult": 2,  # 抵达基地扣双倍血量
    },

    "base_hp": 10,        # 基地初始血量

    # --- 模式与规则式 AI ---
    "default_mode": "manual",   # "manual" / "ai"(规则) / "q"(Q-learning)；运行时按 A 键循环切换
    "ai": {
        "max_towers": 12,       # AI 最多部署的塔数（含手动已建的塔）
        "deploy_interval": 1200,  # 每座塔的部署间隔（毫秒），渐进演示
        "first_delay": 400,       # 开局/切换后首座塔的延迟（毫秒）
        "search_radius": 2,       # 拐角周围搜索空地的半径（格子数）
        "save_towers": 4,         # Boss 波前已有基础火力时，为重炮攒钱的最低塔数
    },

    # --- Q-learning 强化学习 ---
    "q": {
        "alpha": 0.20,            # 初始学习率
        "alpha_end": 0.05,        # 学习率下限（随训练轮次衰减，抑制震荡）
        "alpha_decay": 0.99,      # 学习率每局衰减系数
        "gamma": 0.90,            # 初始折扣因子
        "gamma_end": 0.85,        # 折扣因子下限（随训练轮次衰减）
        "gamma_decay": 0.999,     # 折扣因子每局衰减系数
        "epsilon_start": 1.0,     # 初始探索率
        "epsilon_end": 0.05,      # 探索率下限
        "epsilon_decay": 0.98,    # 每局衰减系数
        "reward_clip": 20.0,      # 单步奖励裁剪阈值（防训练震荡）
        "train_episodes": 200,    # 自动训练局数（首次切入 Q 模式时执行）
        "log_interval": 50,       # 每隔多少局输出一次平均胜率 / 平均奖励
        "print_each_episode": True,  # 训练日志逐局记录完整指标
        "max_train_wave": 6,      # 训练局最多打到第几波（含第 5 波 Boss）
        "max_train_steps": 2000,  # 训练局最大步数（防止单局过长）
        "step_ms": 100,           # 训练每步推进的虚拟毫秒
        "train_speed": 15.0,      # 训练时怪物速度（与 1.0s/2.0s 冷却匹配，仅训练期生效）
        "train_max_towers": 10,   # 训练局塔数上限，兼顾 Boss 火力与金币/位置决策差异
        "max_towers": 12,         # Q 模式正常游戏最多放几座塔
        "deploy_interval": 900,   # Q 模式两次决策的间隔（虚拟毫秒）
        "first_delay": 300,       # Q 模式首次决策延迟（毫秒）
        "max_wave_bucket": 8,     # 状态里波次档的上限
        "max_actions": 16,        # 动作空间：候选建塔格数量（每格再乘塔种数）
        "save_for_boss": True,    # Boss 波前已有基础火力时，为重炮攒钱、不建低价塔
        "reward": {
            "kill": 1.0,          # 消灭普通小怪：正向奖励
            "boss_kill": 6.0,     # 击杀 Boss：额外正向奖励
            "leak": -3.0,         # 小怪到达基地：负向奖励
            "boss_leak": -8.0,    # Boss 到达基地（双倍伤害）：强负向奖励
            "wave_clear": 2.0,    # 清空一波：正向奖励
            "gameover": -10.0,    # 基地失守：强负向奖励
            "spend": 0.02,        # 花费金币成本系数（递减收益，cost * 该系数）
            "waste": -1.5,        # 无效浪费金币（金币不足/重复/路径格动作）：负奖励
        },
    },

    # --- 统计与可视化 ---
    "stats": {
        "print_wave": True,       # 每波结束打印一条统计（仅有窗口的对局）
        "save_dir": "images",     # 训练曲线图输出目录（相对 main.py 所在目录）
        "curve_window": 10,       # 通关率变化曲线的滑动平均窗口（局）
    },

    # --- 路径：网格坐标 (col, row) 拐点列表 ---
    # 规则：>=2 个点，首点=出生点，末点=基地，相邻两点必须同行或同列。
    "path": [
        (0, 2), (5, 2), (5, 6), (10, 6), (10, 3),
        (15, 3), (15, 10), (3, 10), (3, 13), (18, 13),
    ],

    # --- 颜色 ---
    "color": {
        "bg":         (245, 245, 245),   # 背景
        "grid":       (210, 210, 210),   # 网格线
        "path":       (214, 187, 142),   # 路径地面
        "start":      ( 60, 150, 220),   # 出生点
        "base":       (200,  70,  70),   # 基地
        "enemy":      ( 70, 140,  90),   # 普通小怪
        "boss":       ( 60,  30,  80),   # Boss（更大的深色方块）
        "tower":      ( 90,  90, 190),   # 手动模式按钮色
        "tower_ai":   ( 40, 150, 150),   # 规则 AI 模式按钮色
        "tower_q":    (200, 130,  40),   # Q 模式按钮色
        "tower_arrow":  ( 60, 110, 220),   # 箭塔（蓝色）
        "tower_cannon": (200,  70,  60),   # 重炮塔（红色）
        "tower_rapid":  (150,  70, 190),   # 速射塔（紫色）
        "tower_core": (235, 235, 245),   # 塔内芯（小方块）
        "range":      (170, 170, 220),   # 射程方框描边
        "hp_bg":      (120, 120, 120),   # 血条底色
        "hp_enemy":   ( 70, 190,  70),   # 怪物血条
        "hp_base":    (220,  70,  70),   # 基地血条
        "text":       ( 40,  40,  40),   # HUD 文字
    },
}
# ==============================================================

COLS, ROWS, CELL, FPS = CONFIG["cols"], CONFIG["rows"], CONFIG["cell"], CONFIG["fps"]
WIN_W, WIN_H = COLS * CELL, ROWS * CELL

E = CONFIG["enemy"]        # 怪物配置
W = CONFIG["wave"]         # 波次配置
T = CONFIG["tower"]        # 塔通用外观配置（size）
TOWERS = CONFIG["towers"]  # 三类塔的完整参数
TOWER_ORDER = CONFIG["tower_order"]
G = CONFIG["gold"]         # 金钱配置
B = CONFIG["boss"]         # Boss 配置
A = CONFIG["ai"]           # 规则式 AI 配置
Q = CONFIG["q"]            # Q-learning 配置
R = Q["reward"]            # 奖励函数
STATS = CONFIG["stats"]    # 统计配置
C = CONFIG["color"]        # 颜色配置
BASE_HP_MAX = CONFIG["base_hp"]

MODE_MANUAL, MODE_AI, MODE_Q = "manual", "ai", "q"   # 手动 / 规则 AI / Q-learning
MODE_ORDER = (MODE_MANUAL, MODE_AI, MODE_Q)
MODE_LABEL = {MODE_MANUAL: "A: MANUAL", MODE_AI: "A: RULE AI", MODE_Q: "A: Q-LEARN"}
MODE_COLOR = {MODE_MANUAL: "tower", MODE_AI: "tower_ai", MODE_Q: "tower_q"}
DEFAULT_MODE = CONFIG["default_mode"]
KEY_TOGGLE_MODE = pygame.K_a
KEY_SELECT_ARROW, KEY_SELECT_CANNON, KEY_SELECT_RAPID = pygame.K_1, pygame.K_2, pygame.K_3
KEY_TO_TOWER = {KEY_SELECT_ARROW: "arrow", KEY_SELECT_CANNON: "cannon", KEY_SELECT_RAPID: "rapid"}
# 右上角模式按钮矩形 (x, y, w, h)：点击也能切换，兼顾窗口没有键盘焦点的情况
MODE_BUTTON = (WIN_W - 160, 6, 150, 26)

PATH_GRID = CONFIG["path"]
PATH_PX = [(c * CELL + CELL // 2, r * CELL + CELL // 2) for c, r in PATH_GRID]  # 格子中心
START, BASE = PATH_PX[0], PATH_PX[-1]


def check_config():
    """配置合法性检查：路径点不越界、相邻点横平竖直、关键数值为正。"""
    if len(PATH_GRID) < 2:
        raise ValueError("CONFIG['path'] 至少需要 2 个拐点")
    for c, r in PATH_GRID:
        if not (0 <= c < COLS and 0 <= r < ROWS):
            raise ValueError(f"路径点 ({c}, {r}) 超出地图范围 0~{COLS - 1} / 0~{ROWS - 1}")
    for (c1, r1), (c2, r2) in zip(PATH_GRID, PATH_GRID[1:]):
        if c1 != c2 and r1 != r2:
            raise ValueError(f"路径段 ({c1},{r1})->({c2},{r2}) 不是横平竖直的直线")
    if BASE_HP_MAX <= 0 or E["hp"] <= 0 or T["size"] <= 0:
        raise ValueError("base_hp / enemy.hp / tower.size 必须为正数")
    if G["start"] < 0 or G["kill"] <= 0:
        raise ValueError("gold.start 需 >=0，gold.kill 需 >0")
    for kind, spec in TOWERS.items():
        if min(spec["cost"], spec["damage"], spec["range"], spec["cooldown"]) <= 0:
            raise ValueError(f"towers['{kind}'] 的造价/伤害/范围/冷却必须为正数")
    if set(TOWER_ORDER) != set(TOWERS) or CONFIG["default_tower"] not in TOWERS:
        raise ValueError("tower_order 需与 towers 键一致，default_tower 需为已有塔种")
    if B["every"] <= 0 or B["hp_mult"] <= 0 or not (0 < B["speed_mult"] <= 1):
        raise ValueError("boss.every / hp_mult 需 >0，speed_mult 需在 (0,1]")
    if DEFAULT_MODE not in MODE_ORDER:
        raise ValueError("CONFIG['default_mode'] 只能是 'manual' / 'ai' / 'q'")
    if min(A["max_towers"], A["deploy_interval"], A["search_radius"]) <= 0:
        raise ValueError("ai.max_towers / deploy_interval / search_radius 必须为正数")
    if min(Q["max_actions"], Q["train_episodes"], Q["deploy_interval"]) <= 0:
        raise ValueError("q.max_actions / train_episodes / deploy_interval 必须为正数")
    if not (0 <= Q["epsilon_end"] <= Q["epsilon_start"] <= 1):
        raise ValueError("q.epsilon 需满足 0 <= end <= start <= 1")
    if not (0 < Q["alpha_end"] <= Q["alpha"] <= 1 and 0 < Q["gamma_end"] <= Q["gamma"] <= 1):
        raise ValueError("q.alpha / q.gamma 需满足 0 < end <= start <= 1")


def path_tiles():
    """把路径展开成覆盖到的所有格子坐标，用于铺地面色和判断可否建塔。"""
    tiles = []
    for (c1, r1), (c2, r2) in zip(PATH_GRID, PATH_GRID[1:]):
        for c in range(min(c1, c2), max(c1, c2) + 1):
            for r in range(min(r1, r2), max(r1, r2) + 1):
                tiles.append((c, r))
    return tiles


PATH_CELLS = set(path_tiles())   # 路径格集合，建塔时直接 O(1) 排除
PATH_CENTERS = [(c * CELL + CELL // 2, r * CELL + CELL // 2) for c, r in PATH_CELLS]


def _direction(a, b):
    """两网格点之间的方向（只取符号，忽略段长），用于判断拐角。"""
    dc, dr = b[0] - a[0], b[1] - a[1]
    return (1 if dc > 0 else -1 if dc < 0 else 0,
            1 if dr > 0 else -1 if dr < 0 else 0)


def find_corners():
    """从 CONFIG['path'] 自动识别行进路线的拐角（方向变化的中间点，不含起终点）。"""
    corners = []
    for i in range(1, len(PATH_GRID) - 1):
        if _direction(PATH_GRID[i - 1], PATH_GRID[i]) != _direction(PATH_GRID[i], PATH_GRID[i + 1]):
            corners.append(PATH_GRID[i])
    return corners


def can_build(towers, col, row):
    """建塔合法性：在地图内、不在怪物路径上、该格尚无塔。手动与 AI 共用同一套规则。"""
    if not (0 <= col < COLS and 0 <= row < ROWS):
        return False
    if (col, row) in PATH_CELLS:
        return False
    return all(t.col != col or t.row != row for t in towers)


MAX_RANGE = max(s["range"] for s in TOWERS.values())   # 候选格评分用最大射程


def cover_count(col, row, r2=None):
    """某格能覆盖到多少路径格中心，用于候选格评分与塔位置观测。"""
    r2 = MAX_RANGE ** 2 if r2 is None else r2
    x, y = col * CELL + CELL // 2, row * CELL + CELL // 2
    return sum(1 for px, py in PATH_CENTERS if (px - x) ** 2 + (py - y) ** 2 <= r2)


def build_q_actions():
    """Q 学习候选建塔格：非路径格中，按射程覆盖路径格数取前 N 个。"""
    scored = []
    for c in range(COLS):
        for row in range(ROWS):
            if (c, row) in PATH_CELLS:
                continue
            cover = cover_count(c, row)
            if cover:
                scored.append((-cover, c, row))
    scored.sort()
    return [(c, row) for _, c, row in scored[:Q["max_actions"]]]


Q_CELLS = build_q_actions()                                   # 候选建塔坐标
Q_ACTIONS = [(ci, kind) for ci in range(len(Q_CELLS)) for kind in TOWER_ORDER]  # 动作=(格下标,塔种)


def action_info(action):
    """把 Q 动作下标拆成 (col, row, kind)。"""
    ci, kind = Q_ACTIONS[action]
    c, row = Q_CELLS[ci]
    return c, row, kind


class Enemy:
    """沿固定路径匀速前进的怪物；hp<=0 死亡，arrived=True 表示抵达基地。is_boss 区分 Boss。"""

    def __init__(self, hp, is_boss=False):
        self.x, self.y = PATH_PX[0]
        self.index = 1                 # 当前正在走向的路径点下标
        self.hp = self.max_hp = hp
        self.arrived = False
        self.is_boss = is_boss
        # Boss：血量为 6 倍（由外部传入）、慢 20%、大深色块、2.5 倍金币、双倍基地伤害
        self.speed = E["speed"] * (B["speed_mult"] if is_boss else 1.0)
        self.size = B["size"] if is_boss else E["size"]
        self.gold = int(round(G["kill"] * (B["gold_mult"] if is_boss else 1.0)))
        self.base_damage = E["damage"] * (B["base_damage_mult"] if is_boss else 1)

    def update(self):
        """推进一帧；本帧能走完当前段时对齐到拐点，避免越过拐点抖动。"""
        if self.arrived:
            return
        tx, ty = PATH_PX[self.index]
        dx, dy = tx - self.x, ty - self.y
        dist = (dx * dx + dy * dy) ** 0.5

        if dist <= self.speed:
            self.x, self.y = tx, ty
            self.index += 1
            if self.index >= len(PATH_PX):
                self.arrived = True     # 走到最后一个点 = 抵达基地
        else:
            self.x += dx / dist * self.speed
            self.y += dy / dist * self.speed

    def draw(self, surface):
        half = self.size / 2
        color = C["boss"] if self.is_boss else C["enemy"]
        pygame.draw.rect(surface, color, (self.x - half, self.y - half, self.size, self.size))
        # 头顶血条（两个矩形，不用图片）
        bw, bh = self.size, 5 if self.is_boss else 4
        bx, by = self.x - half, self.y - half - 7
        pygame.draw.rect(surface, C["hp_bg"], (bx, by, bw, bh))
        pygame.draw.rect(surface, C["hp_enemy"], (bx, by, bw * max(0, self.hp) / self.max_hp, bh))


class Tower:
    """建在格子中心的防御塔：冷却结束后攻击射程内第一个存活怪物；重炮塔命中后溅射。"""

    def __init__(self, col, row, kind="arrow", by_ai=False, by_q=False):
        self.col, self.row = col, row
        self.kind = kind               # "arrow" 箭塔 / "cannon" 重炮塔 / "rapid" 速射塔
        self.spec = TOWERS[kind]
        self.by_ai = by_ai             # 仅用于颜色区分，便于观察规则 AI 部署结果
        self.by_q = by_q               # 仅用于颜色区分，便于观察 Q-learning 部署结果
        self.x, self.y = col * CELL + CELL // 2, row * CELL + CELL // 2
        self.last_shot = -(10 ** 9)   # 保证建好后可立即开火

    def update(self, now, enemies):
        spec = self.spec
        if now - self.last_shot < spec["cooldown"]:
            return
        r2 = spec["range"] ** 2
        target = None
        for e in enemies:
            if e.hp <= 0 or e.arrived:
                continue
            dx, dy = e.x - self.x, e.y - self.y
            if dx * dx + dy * dy <= r2:
                if target is None or (E["focus_boss"] and e.is_boss and not target.is_boss):
                    target = e
                if target.is_boss and E["focus_boss"]:
                    break              # 射程内发现 Boss，优先集火
        if target is None:
            return
        target.hp -= spec["damage"]
        self.last_shot = now
        # 重炮塔：命中点对周围小范围怪物造成溅射伤害
        if spec["splash"] > 0:
            s2 = spec["splash"] ** 2
            for e in enemies:
                if e is target or e.hp <= 0 or e.arrived:
                    continue
                dx, dy = e.x - target.x, e.y - target.y
                if dx * dx + dy * dy <= s2:
                    e.hp -= spec["splash_damage"]

    def draw(self, surface):
        spec = self.spec
        r = spec["range"]
        pygame.draw.rect(surface, C["range"], (self.x - r, self.y - r, 2 * r, 2 * r), 1)
        half = T["size"] / 2
        # 塔身颜色 = 塔种（箭塔蓝 / 重炮塔红 / 速射塔紫）；内芯颜色 = 归属（手动白 / 规则青 / Q 橙）
        pygame.draw.rect(surface, C[spec["color"]], (self.x - half, self.y - half, T["size"], T["size"]))
        core = C["tower_q"] if self.by_q else C["tower_ai"] if self.by_ai else C["tower_core"]
        inner = T["size"] / 3
        pygame.draw.rect(surface, core, (self.x - inner / 2, self.y - inner / 2, inner, inner))


class AutoDeployAI:
    """
    规则式自动部署 AI（保底演示用，无强化学习 / 无神经网络 / 不读怪物实时数据）。

    决策规则，全部来自静态地图几何：
        1. find_corners() 自动从路径拐点识别行进方向的改变处 = 拐角
        2. 按路径顺序【轮询】拐角，第一圈保证每个拐角附近先有一座塔
        3. 每个拐角周围 search_radius 半径内，用 can_build() 过滤出合法空地
        4. 候选格必须射程够得到拐角中心；再按「覆盖路径格数多 > 离拐角近」打分
        5. 每 deploy_interval 毫秒部署一座，直到达到 max_towers
    塔的放置一律走 Game.try_build()，因此与手动建塔共享校验，绝不会落在路径上。
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.corners = find_corners()
        self.next_corner = 0       # 轮询指针：优先照顾还没轮到的拐角
        self.deployed = 0          # AI 累计部署数
        self.next_deploy_at = None # None = 未激活，首次 update 时重置节奏

    def activate(self, now):
        """进入 AI 模式（或重新进入）时重置部署节奏，不清除已有塔。"""
        self.next_deploy_at = now + A["first_delay"]

    def choose_kind(self, game):
        """
        按怪物类型（Boss 在场）/ Boss 血量 / 金币余额选塔种，并提前攒钱针对 Boss 波：
            - Boss 在场：优先重炮集火，钱不够用速射塔高频补刀，再退箭塔
            - Boss 波/前一波：优先补重炮；已有基础火力但钱不够时攒钱，不浪费在低价塔
            - 常规波：先铺 2 座箭塔打底，再按金币混搭速射（高频）与重炮（群伤）
        金币不足或该塔种不在 allowed_towers 时返回 None，不执行放塔。
        """
        allowed = game.allowed_towers
        cost = lambda kind: TOWERS[kind]["cost"]
        affordable = lambda kind: kind in allowed and game.gold >= cost(kind)

        # 1) Boss 在场：按剩余血量选择火力，优先高伤重炮集火
        boss = next((e for e in game.enemies if e.is_boss and e.hp > 0), None)
        if boss is not None:
            for kind in ("cannon", "rapid", "arrow"):
                if affordable(kind):
                    return kind
            return None

        # 2) Boss 波 / Boss 前一波：提前补重炮，必要时攒钱
        boss_near = (game.wave % B["every"] == B["every"] - 1) or \
                    (game.wave % B["every"] == 0 and game.wave > 0)
        if boss_near:
            if affordable("cannon"):
                return "cannon"
            if "cannon" in allowed and len(game.towers) >= A["save_towers"]:
                return None                       # 攒钱等重炮，不浪费金币
            for kind in ("rapid", "arrow"):
                if affordable(kind):
                    return kind
            return None

        # 3) 常规波：性价比箭塔打底 -> 速射高频 -> 重炮群伤混搭
        arrows = sum(1 for t in game.towers if t.kind == "arrow")
        cannons = sum(1 for t in game.towers if t.kind == "cannon")
        rapids = sum(1 for t in game.towers if t.kind == "rapid")
        if arrows < 2 and affordable("arrow"):
            return "arrow"
        if affordable("cannon") and game.gold >= cost("cannon") + cost("arrow") \
                and cannons <= arrows // 2:
            return "cannon"
        if affordable("rapid") and rapids <= arrows:
            return "rapid"
        for kind in ("cannon", "arrow"):
            if affordable(kind):
                return kind
        return None

    def best_cell(self, game, corner, kind):
        """返回拐角附近最优的合法建塔格 (col, row)；没有空地则返回 None。"""
        cc, cr = corner
        cx, cy = cc * CELL + CELL // 2, cr * CELL + CELL // 2  # 拐角中心
        radius = A["search_radius"]
        r2 = TOWERS[kind]["range"] ** 2
        best, fallback = None, None
        for dc in range(-radius, radius + 1):
            for dr in range(-radius, radius + 1):
                col, row = cc + dc, cr + dr
                if not can_build(game.towers, col, row):
                    continue
                x, y = col * CELL + CELL // 2, row * CELL + CELL // 2
                cover = sum(1 for px, py in PATH_CENTERS
                            if (px - x) ** 2 + (py - y) ** 2 <= r2)
                # 排序键：覆盖数降序 -> 到拐角距离升序 -> 坐标稳定
                key = (-cover, dc * dc + dr * dr, col, row)
                if fallback is None or key < fallback[0]:
                    fallback = (key, col, row)
                # 硬约束：射程必须真的够得到拐角中心，才算「守住这个拐角」
                if (x - cx) ** 2 + (y - cy) ** 2 <= r2:
                    if best is None or key < best[0]:
                        best = (key, col, row)
        chosen = best or fallback   # 没有能覆盖拐角的空地时，退而求其次
        return (chosen[1], chosen[2]) if chosen else None

    def update(self, now, game):
        if self.next_deploy_at is None:
            self.activate(now)
        if now < self.next_deploy_at:
            return
        self.next_deploy_at = now + A["deploy_interval"]

        if len(game.towers) >= A["max_towers"] or not self.corners:
            return
        kind = self.choose_kind(game)
        if kind is None:                          # 金币不足，不执行放塔动作
            return
        n = len(self.corners)
        for offset in range(n):                     # 从轮询指针开始找可用拐角
            i = (self.next_corner + offset) % n
            cell = self.best_cell(game, self.corners[i], kind)
            if cell is not None:
                if game.try_build(cell[0], cell[1], kind=kind, by_ai=True):
                    self.next_corner = (i + 1) % n
                    self.deployed += 1
                    return


class QLearningAgent:
    """
    表格型 Q-learning（无神经网络、无第三方依赖）。

    状态： (波次档, 基地血档, 金币档, 箭塔档, 重炮档, 速射档, Boss血档, 塔位置覆盖档)
           —— 覆盖金币、已建三塔种类、塔位置、Boss 剩余血量，离散化以控制 Q 表规模。
    动作： Q_ACTIONS = (候选格, 塔种) 组合，含三塔种；金币不足的塔种不进入合法动作。
    奖励： 击杀/Boss击杀/清波 + ；漏怪/Boss漏怪/失守/花费/浪费 - （见 CONFIG['q']['reward']）。
    更新： Q(s,a) += alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))，
           alpha / gamma / epsilon 随训练轮次衰减，单步奖励裁剪抑制震荡。
    """

    def __init__(self):
        self.q = {}                       # (state, action_index) -> Q 值
        self.epsilon = Q["epsilon_start"]
        self.alpha = Q["alpha"]
        self.gamma = Q["gamma"]
        self.episodes = 0
        self.trained = False
        self.last = None                  # 上一步 (state, action)，用于时序差分更新
        self.last_episode = None
        self.history = []                 # 每局完整训练日志
        self.total_reward = 0.0

    def encode_state(self, game):
        """离散状态：波次 / 基地血 / 金币 / 箭塔数 / 重炮数 / 速射数 / Boss 血 / 塔位置覆盖。"""
        wave_b = min(game.wave, Q["max_wave_bucket"])
        hp_b = min(4, max(0, game.base_hp * 4 // max(1, BASE_HP_MAX)))
        gold_b = min(4, game.gold // 50)  # 每 50 金币一档
        arrow_b = min(4, sum(1 for t in game.towers if t.kind == "arrow"))
        cannon_b = min(4, sum(1 for t in game.towers if t.kind == "cannon"))
        rapid_b = min(4, sum(1 for t in game.towers if t.kind == "rapid"))
        # Boss 剩余血量档：0=场上无 Boss，1~4 按剩余血量比例
        boss = next((e for e in game.enemies if e.is_boss and e.hp > 0), None)
        boss_b = 0 if boss is None else min(4, max(1, int(boss.hp / boss.max_hp * 4) + 1))
        # 塔位置观测：已覆盖的路径格并集档（体现塔布点的空间分布）
        covered = set()
        for t in game.towers:
            r2 = t.spec["range"] ** 2
            for idx, (px, py) in enumerate(PATH_CENTERS):
                if (px - t.x) ** 2 + (py - t.y) ** 2 <= r2:
                    covered.add(idx)
        pos_b = min(4, len(covered) // 8)
        return (wave_b, hp_b, gold_b, arrow_b, cannon_b, rapid_b, boss_b, pos_b)

    def legal_actions(self, game):
        """合法动作：塔种可用、位置可建、金币足够；避免无效/重复/超支动作。"""
        allowed = game.allowed_towers
        return [i for i, (ci, kind) in enumerate(Q_ACTIONS)
                if kind in allowed
                and game.gold >= TOWERS[kind]["cost"]
                and can_build(game.towers, Q_CELLS[ci][0], Q_CELLS[ci][1])]

    def choose_action(self, game, state):
        legal = self.legal_actions(game)
        if not legal:
            return None
        if random.random() < self.epsilon:
            return random.choice(legal)                    # 探索
        # 利用；随机打破平局，避免始终选第 0 个动作
        return max(legal, key=lambda a: (self.q.get((state, a), 0.0), random.random()))

    def learn(self, state, action, reward, next_state, done=False):
        if state is None or action is None:
            return
        reward = max(-Q["reward_clip"], min(Q["reward_clip"], reward))  # 裁剪防震荡
        key = (state, action)
        old = self.q.get(key, 0.0)
        future = 0.0 if done else max(
            (self.q.get((next_state, a), 0.0) for a in range(len(Q_ACTIONS))), default=0.0)
        self.q[key] = old + self.alpha * (reward + self.gamma * future - old)

    def observe(self, reward, next_state, done=False):
        """拿到自上次决策以来累积的奖励，对上一步 (s,a) 做一次 TD 更新。"""
        self.total_reward += reward
        if self.last is not None:
            self.learn(self.last[0], self.last[1], reward, next_state, done)
            if done:
                self.last = None

    def begin_episode(self):
        self.last = None
        self.total_reward = 0.0

    def finish_episode(self, game, steps):
        """结算终局奖励、衰减 alpha/gamma/epsilon、记录本局完整统计。"""
        self.observe(game.event_reward, self.encode_state(game), done=True)
        self.last = None
        self.episodes += 1
        self.epsilon = max(Q["epsilon_end"], self.epsilon * Q["epsilon_decay"])
        self.alpha = max(Q["alpha_end"], self.alpha * Q["alpha_decay"])
        self.gamma = max(Q["gamma_end"], self.gamma * Q["gamma_decay"])
        self.last_episode = {
            "episode": self.episodes, "wave": game.wave,
            "kills": game.normal_kills, "boss_kills": game.boss_kills,
            "boss_leaks": game.boss_leaks, "leaks": game.leaks,
            "base_hp": game.base_hp, "gold": game.gold, "towers": len(game.towers),
            "steps": steps, "reward": round(self.total_reward, 2),
            "win": (not game.gameover) and game.base_hp > 0,
            "epsilon": round(self.epsilon, 3), "alpha": round(self.alpha, 3),
        }
        self.history.append(self.last_episode)
        return self.last_episode


def draw_map(surface):
    """绘制静态地图：背景 -> 路径格 -> 网格线 -> 出生点/基地。"""
    surface.fill(C["bg"])
    for c, r in PATH_CELLS:
        pygame.draw.rect(surface, C["path"], (c * CELL, r * CELL, CELL, CELL))
    for i in range(COLS + 1):
        pygame.draw.line(surface, C["grid"], (i * CELL, 0), (i * CELL, WIN_H))
    for j in range(ROWS + 1):
        pygame.draw.line(surface, C["grid"], (0, j * CELL), (WIN_W, j * CELL))
    s = CELL - 10
    pygame.draw.rect(surface, C["start"], (START[0] - s / 2, START[1] - s / 2, s, s))
    pygame.draw.rect(surface, C["base"],  (BASE[0]  - s / 2, BASE[1]  - s / 2, s, s))


class Game:
    """持有全部运行时状态：怪物 / 塔 / 波次 / 基地血量。"""

    def __init__(self, screen=None, mode=None, q_agent=None, allowed_towers=None):
        self.screen = screen                     # None = 无渲染训练模式
        self.font = pygame.font.SysFont(None, 22) if screen is not None else None
        self.big_font = pygame.font.SysFont(None, 48) if screen is not None else None
        self.mode_override = mode                # 训练局可指定模式
        self.q_agent = q_agent                   # 训练局可注入已有 agent
        self.allowed_towers = tuple(allowed_towers) if allowed_towers else TOWER_ORDER
        self.reset()

    def reset(self):
        now = pygame.time.get_ticks()
        self.enemies = []
        self.towers = []
        self.base_hp = BASE_HP_MAX
        self.wave = 0
        self.wave_active = False       # False = 波间准备 / 尚未开始
        self.spawn_left = 0            # 本波剩余待刷怪物数
        self.next_spawn = 0
        self.next_wave_at = now + W["gap"]  # 开局准备时间
        self.hp = E["hp"]              # 当前波的普通小怪血量
        self.gold = G["start"]         # 开局初始金币
        self.gold_spent = 0            # 本局累计建塔花费（用于金币利用效率统计）
        self.selected_tower = CONFIG["default_tower"]   # 手动模式当前选中的塔种
        self.kills = 0                 # 本局总击杀（含 Boss）
        self.normal_kills = 0          # 普通小怪击杀数
        self.boss_kills = 0            # Boss 击杀数
        self.leaks = 0                 # 本局总漏怪数（含 Boss）
        self.boss_leaks = 0            # Boss 漏怪数
        self.gameover = False

        # 量化统计 + 强化学习奖励累积
        self.event_reward = 0.0
        self.wave_stats = []           # 每波一条：基地血量 / 击杀 / 漏怪 ...
        self.wave_start_kills = 0
        self.wave_start_leaks = 0

        self.mode = self.mode_override or DEFAULT_MODE
        self.ai = AutoDeployAI()
        # 窗口模式用真实时钟激活；无渲染评估让 ai.update() 首次用传入的虚拟时钟激活，保证可复现
        if self.mode == MODE_AI and self.screen is not None:
            self.ai.activate(now)
        self.q_next_decide_at = None

    def start_wave(self, now):
        """开启下一波：怪物数量与血量按波次递增；每第 5 波末尾追加 1 只 Boss。"""
        self.wave += 1
        self.boss_in_wave = (self.wave % B["every"] == 0)
        self.spawn_left = W["count"] + (self.wave - 1) * W["count_growth"] + \
                          (1 if self.boss_in_wave else 0)
        self.hp = E["hp"] + (self.wave - 1) * E["hp_growth"]
        self.next_spawn = now
        self.wave_active = True
        self.wave_start_kills = self.kills
        self.wave_start_leaks = self.leaks

    def try_build(self, col, row, kind=None, by_ai=False, by_q=False):
        """唯一的建塔入口：路径/重复/金币不足均拦截；成功则扣对应造价。"""
        if kind is None:
            kind = self.selected_tower
        if kind not in self.allowed_towers:
            return False
        if not can_build(self.towers, col, row):
            return False
        cost = TOWERS[kind]["cost"]
        if self.gold < cost:                       # 金币不足禁止放塔
            return False
        self.gold -= cost
        self.gold_spent += cost
        self.towers.append(Tower(col, row, kind, by_ai, by_q))
        return True

    def ensure_q_agent(self, now):
        """首次进入 Q 模式时自动训练一次；之后直接复用训练好的 Q 表。"""
        if self.q_agent is None:
            print("首次进入 Q-learning 模式，开始自动训练（请稍候）...")
            self.q_agent = QLearningAgent()
            train_q_agent(self.q_agent)
        if self.q_next_decide_at is None:
            self.q_next_decide_at = now + Q["first_delay"]

    def cycle_mode(self, now):
        """手动 -> 规则 AI -> Q-learning -> 手动，循环切换，不清除已建的塔。"""
        i = MODE_ORDER.index(self.mode)
        self.mode = MODE_ORDER[(i + 1) % len(MODE_ORDER)]
        if self.mode == MODE_AI:
            self.ai.activate(now)
        elif self.mode == MODE_Q:
            self.ensure_q_agent(now)

    def q_decide(self, now):
        """Q 模式一次决策：结算上一步奖励 -> 选候选格 -> 建塔。"""
        self.ensure_q_agent(now)
        if now < self.q_next_decide_at:
            return
        self.q_next_decide_at = now + Q["deploy_interval"]
        if len(self.towers) >= Q["max_towers"]:
            return

        agent = self.q_agent
        state = agent.encode_state(self)
        reward = self.event_reward          # 取走自上次决策以来的累积奖励
        self.event_reward = 0.0
        agent.observe(reward, state)        # 用 TD 更新上一步的 (s,a)

        # Boss 波前已有基础火力但钱不够重炮时，攒钱布局火力（减少低价塔浪费）
        if Q["save_for_boss"] and "cannon" in self.allowed_towers:
            pre_boss = (self.wave % B["every"] == B["every"] - 1)
            if pre_boss and self.gold < TOWERS["cannon"]["cost"] \
                    and len(self.towers) >= A["save_towers"]:
                agent.last = None
                return

        action = agent.choose_action(self, state)
        if action is not None:
            c, row, kind = action_info(action)
            if self.try_build(c, row, kind=kind, by_q=True):
                agent.last = (state, action)
                self.event_reward -= TOWERS[kind]["cost"] * R["spend"]  # 花费金币的收益评估
                return
            # 无效动作（金币不足 / 重复 / 路径格）给予负奖励
            self.event_reward += R["waste"]
        agent.last = None

    def handle_event(self, event):
        """A 键/按钮切模式；1/2/3 选塔种；手动模式左键建塔。"""
        if event.type == pygame.KEYDOWN:
            if event.key == KEY_TOGGLE_MODE:
                self.cycle_mode(pygame.time.get_ticks())
                return
            if event.key in KEY_TO_TOWER:
                self.selected_tower = KEY_TO_TOWER[event.key]
                return
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1 or self.gameover:
            return
        # 点右上角按钮切换模式（第一次点击会同时让窗口获得键盘焦点）
        bx, by, bw, bh = MODE_BUTTON
        if bx <= event.pos[0] <= bx + bw and by <= event.pos[1] <= by + bh:
            self.cycle_mode(pygame.time.get_ticks())
            return
        if self.mode != MODE_MANUAL:
            return
        col, row = event.pos[0] // CELL, event.pos[1] // CELL
        self.try_build(col, row)

    def update(self, now):
        if self.gameover:
            return

        # 0) 自动部署：规则 AI / Q-learning（放在最前，本帧新建的塔立刻能开火）
        if self.mode == MODE_AI:
            self.ai.update(now, self)
        elif self.mode == MODE_Q:
            self.q_decide(now)

        # 1) 波次调度：准备阶段到点开波；随后同帧即可按间隔出怪
        if not self.wave_active and now >= self.next_wave_at:
            self.start_wave(now)
        if self.wave_active and self.spawn_left > 0 and now >= self.next_spawn:
            # 本波最后一只且为第 5 的倍数波 -> Boss（6 倍血、慢 20%）
            is_boss = self.boss_in_wave and self.spawn_left == 1
            hp = self.hp * B["hp_mult"] if is_boss else self.hp
            self.enemies.append(Enemy(hp, is_boss=is_boss))
            self.spawn_left -= 1
            self.next_spawn = now + W["spawn_interval"]

        # 2) 怪物移动；抵达基地扣血并记为漏怪（Boss 双倍伤害 + 强负奖励）
        for e in self.enemies:
            e.update()
            if e.arrived:
                self.base_hp -= e.base_damage
                self.leaks += 1
                if e.is_boss:
                    self.boss_leaks += 1
                    self.event_reward += R["boss_leak"]
                else:
                    self.event_reward += R["leak"]

        # 3) 塔自动索敌攻击
        for t in self.towers:
            t.update(now, self.enemies)

        # 4) 清理死亡 / 抵达的怪物；按类型返金币并给奖励
        alive = []
        for e in self.enemies:
            if e.arrived:
                continue
            if e.hp <= 0:
                self.kills += 1
                self.gold += e.gold                # 击杀返金币（Boss 2.5 倍）
                if e.is_boss:
                    self.boss_kills += 1
                    self.event_reward += R["boss_kill"]
                else:
                    self.normal_kills += 1
                    self.event_reward += R["kill"]
                continue
            alive.append(e)
        self.enemies = alive

        # 5) 基地失守
        if self.base_hp <= 0:
            self.base_hp = 0
            self.gameover = True
            self.event_reward += R["gameover"]     # 强负奖励
            if self.screen is not None:
                self.summary()
            return

        # 6) 本波刷完且场上清空 -> 记录统计并进入下一波准备期
        if self.wave_active and self.spawn_left == 0 and not self.enemies:
            self.wave_active = False
            self.next_wave_at = now + W["gap"]
            self.event_reward += R["wave_clear"]
            self.record_wave_stats()

    def record_wave_stats(self):
        """量化统计：每波记录基地剩余血量 / 消灭怪物数 / 漏怪数 / 金币结余。"""
        rec = {
            "wave": self.wave,
            "base_hp": self.base_hp,
            "kills": self.kills - self.wave_start_kills,
            "leaks": self.leaks - self.wave_start_leaks,
            "gold": self.gold,
            "towers": len(self.towers),
            "mode": self.mode,
        }
        self.wave_stats.append(rec)
        if STATS["print_wave"] and self.screen is not None:
            print(f"[wave {rec['wave']}] base_hp={rec['base_hp']}/{BASE_HP_MAX} "
                  f"kills={rec['kills']} leaks={rec['leaks']} "
                  f"gold={rec['gold']} towers={rec['towers']}")

    def summary(self):
        """输出本局对局统计数据。"""
        print(f"\n=== 对局统计（{self.mode}）===")
        print(f"波次 {self.wave} | 基地 {self.base_hp}/{BASE_HP_MAX} | "
              f"击杀 {self.kills}(Boss {self.boss_kills}) | 漏怪 {self.leaks}"
              f"(Boss {self.boss_leaks}) | 金币 {self.gold} | 塔 {len(self.towers)}")
        for s in self.wave_stats:
            print(f"  wave {s['wave']}: base_hp={s['base_hp']} "
                  f"kills={s['kills']} leaks={s['leaks']} gold={s['gold']}")
        print("")

    def draw(self, now):
        draw_map(self.screen)

        # 基地头顶血条
        bw, bh = CELL - 6, 5
        bx, by = BASE[0] - bw / 2, BASE[1] - CELL / 2 - 8
        pygame.draw.rect(self.screen, C["hp_bg"], (bx, by, bw, bh))
        pygame.draw.rect(self.screen, C["hp_base"], (bx, by, bw * self.base_hp / BASE_HP_MAX, bh))

        for t in self.towers:
            t.draw(self.screen)
        for e in self.enemies:
            e.draw(self.screen)

        # HUD（纯文字 + 一个模式按钮矩形，无图片）
        state = "FIGHT" if self.wave_active else "READY"
        boss = next((e for e in self.enemies if e.is_boss), None)
        boss_tag = f"   BOSS hp={int(max(0, boss.hp))}/{int(boss.max_hp)}" if boss else ""
        line1 = (f"Wave {self.wave} [{state}]   Base {self.base_hp}/{BASE_HP_MAX}   "
                 f"Gold {self.gold}   Towers {len(self.towers)}   "
                 f"Kills {self.kills}   Leaks {self.leaks}{boss_tag}")
        if self.wave_active:
            line2 = f"Enemies {len(self.enemies)}   To spawn {self.spawn_left}"
        else:
            line2 = f"Next wave in {max(0, (self.next_wave_at - now) / 1000):.1f}s"
        if self.mode == MODE_Q and self.q_agent is not None:
            line2 += (f"   Q {self.q_agent.episodes}ep eps={self.q_agent.epsilon:.2f} "
                      f"states={len(self.q_agent.q)}")
        else:
            line2 += f"   AI placed {self.ai.deployed}"
        sel = TOWERS[self.selected_tower]
        line3 = (f"A / button: MANUAL > RULE AI > Q-LEARN   |   "
                 f"1:Arrow({TOWERS['arrow']['cost']}) 2:Cannon({TOWERS['cannon']['cost']}) "
                 f"3:Rapid({TOWERS['rapid']['cost']}) now={sel['name']}")
        lines = [line1, line2, line3]
        if self.wave_stats:
            s = self.wave_stats[-1]
            lines.append(f"Last wave {s['wave']}: base_hp={s['base_hp']} "
                         f"kills={s['kills']} leaks={s['leaks']} gold={s['gold']}")
        for i, text in enumerate(lines):
            self.screen.blit(self.font.render(text, True, C["text"]), (10, 8 + i * 20))

        # 右上角模式按钮：显示当前模式，点击即可切换
        bx, by, bw, bh = MODE_BUTTON
        pygame.draw.rect(self.screen, C[MODE_COLOR[self.mode]], (bx, by, bw, bh), 2)
        txt = self.font.render(MODE_LABEL[self.mode], True, C["text"])
        self.screen.blit(txt, (bx + (bw - txt.get_width()) / 2,
                               by + (bh - txt.get_height()) / 2))

        if self.gameover:
            msg = self.big_font.render("GAME OVER", True, C["base"])
            self.screen.blit(msg, (WIN_W / 2 - msg.get_width() / 2, WIN_H / 2 - 24))


def _rolling_avg(vals, window):
    """滑动平均（窗口内含当前点），用于平滑奖励与通关率曲线。"""
    out = []
    for i in range(len(vals)):
        lo = max(0, i - window + 1)
        seg = vals[lo:i + 1]
        out.append(sum(seg) / len(seg))
    return out


def _draw_curve(surface, series, rect, vmin, vmax, color, width=2):
    """在矩形区域内画一条折线；数据点过多时按画布宽度降采样。"""
    x0, y0, w, h = rect
    n = len(series)
    if n < 2:
        return
    stride = max(1, n // max(1, w))
    span = max(1e-9, vmax - vmin)
    pts = []
    for i in range(0, n, stride):
        x = x0 + (i / (n - 1)) * w
        y = y0 + h - (series[i] - vmin) / span * h
        pts.append((int(round(x)), int(round(y))))
    if pts[-1][0] < int(round(x0 + w)):
        y = y0 + h - (series[-1] - vmin) / span * h
        pts.append((int(round(x0 + w)), int(round(y))))
    if len(pts) >= 2:
        pygame.draw.lines(surface, color, False, pts, width)


def _make_curve_image(title, ylabel, series_list, vmin, vmax):
    """纯 pygame 几何绘制折线图：标题 / 网格 / 坐标轴 / 图例 / 多条曲线。"""
    w_img, h_img = 960, 420
    surf = pygame.Surface((w_img, h_img))
    surf.fill((255, 255, 255))
    font = pygame.font.SysFont(None, 20)
    title_font = pygame.font.SysFont(None, 26)
    plot = (78, 66, w_img - 112, h_img - 126)
    x0, y0, w, h = plot
    surf.blit(title_font.render(title, True, (35, 35, 35)), (20, 16))
    surf.blit(font.render(ylabel, True, (80, 80, 80)), (12, y0 - 20))
    surf.blit(font.render("Episode", True, (80, 80, 80)), (x0 + w - 60, y0 + h + 26))
    span = max(1e-9, vmax - vmin)
    for i in range(6):                            # 水平网格 + Y 轴刻度
        val = vmin + span * i / 5
        y = int(round(y0 + h - (val - vmin) / span * h))
        pygame.draw.line(surf, (225, 225, 225), (x0, y), (x0 + w, y))
        txt = f"{val:.0f}" if span >= 10 else f"{val:.1f}"
        lbl = font.render(txt, True, (110, 110, 110))
        surf.blit(lbl, (x0 - lbl.get_width() - 8, y - lbl.get_height() // 2))
    pygame.draw.rect(surf, (90, 90, 90), (x0, y0, w, h), 1)
    for _, vals, color in series_list:
        _draw_curve(surf, vals, plot, vmin, vmax, color)
    lx = x0 + 10
    for name, vals, color in series_list:         # 图例
        pygame.draw.rect(surf, color, (lx, y0 + h + 34, 16, 4))
        lbl = font.render(name, True, (60, 60, 60))
        surf.blit(lbl, (lx + 22, y0 + h + 26))
        lx += 22 + lbl.get_width() + 24
    return surf


def save_training_curves(history, prefix="q_train", out_dir=None):
    """把训练日志绘制成「奖励曲线」与「通关率变化曲线」两张本地 PNG。"""
    if not history:
        return []
    if not pygame.get_init():
        pygame.init()
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), STATS["save_dir"])
    os.makedirs(out_dir, exist_ok=True)
    rewards = [r["reward"] for r in history]
    wins = [1.0 if r["win"] else 0.0 for r in history]
    win_rate = [v * 100 for v in _rolling_avg(wins, STATS["curve_window"])]
    avg_reward = _rolling_avg(rewards, STATS["curve_window"])
    r_lo, r_hi = min(rewards), max(rewards)
    pad = max(1.0, (r_hi - r_lo) * 0.1)
    r_lo, r_hi = r_lo - pad, r_hi + pad
    n = len(history)
    img_reward = _make_curve_image(
        f"Training Reward Curve  ({n} episodes)", "Reward",
        [("reward", rewards, (150, 170, 210)), ("moving avg", avg_reward, (210, 90, 60))],
        r_lo, r_hi)
    img_win = _make_curve_image(
        f"Win Rate Curve  (window={STATS['curve_window']}, {n} episodes)", "Win %",
        [("win rate %", win_rate, (60, 160, 90))], 0.0, 100.0)
    p1 = os.path.join(out_dir, f"{prefix}_reward.png")
    p2 = os.path.join(out_dir, f"{prefix}_winrate.png")
    pygame.image.save(img_reward, p1)
    pygame.image.save(img_win, p2)
    print(f"[curve] 已保存训练曲线：{p1} / {p2}")
    return [p1, p2]


def train_q_agent(agent, episodes=None, save_curves=True, curve_prefix="q_train",
                  verbose=True, allowed_towers=None):
    """
    无渲染快速模拟多局，自动训练 Q 表。
    - 逐局日志：总奖励 / 存活波数 / 小怪击杀 / Boss 击杀与漏怪 / 基地剩余血量 / 金币结余
    - 每 log_interval(50) 轮输出平均胜率与平均奖励；训练结束可选保存两张曲线图
    训练时临时提高怪物速度并限制塔数，结束后恢复原参数，不影响正常游戏。
    """
    episodes = Q["train_episodes"] if episodes is None else episodes
    old_speed, old_max = E["speed"], Q["max_towers"]
    E["speed"] = Q["train_speed"]                 # 训练期加速
    Q["max_towers"] = Q["train_max_towers"]       # 训练期少给塔，让决策产生差异
    if verbose:
        print(f"\n=== Q-learning 自动训练：{episodes} 局 ===")
        print("episode  reward    wave  kills  bossK  bossL  baseHP  gold  win  eps   alpha")
    recent = []
    try:
        for ep in range(1, episodes + 1):
            game = Game(screen=None, mode=MODE_Q, q_agent=agent, allowed_towers=allowed_towers)
            game.next_wave_at = 0          # 训练局立刻开波，不等准备时间
            agent.begin_episode()
            steps = 0
            while (not game.gameover and game.wave < Q["max_train_wave"]
                   and steps < Q["max_train_steps"]):
                game.update(steps * Q["step_ms"])
                steps += 1
            rec = agent.finish_episode(game, steps)
            recent.append(rec)
            if verbose and Q["print_each_episode"]:
                print(f"{ep:7d}  {rec['reward']:7.2f}  {rec['wave']:5d}  "
                      f"{rec['kills']:5d}  {rec['boss_kills']:5d}  {rec['boss_leaks']:5d}  "
                      f"{rec['base_hp']:6d}  {rec['gold']:4d}  "
                      f"{int(rec['win']):3d}  {rec['epsilon']:.3f}  {rec['alpha']:.3f}")
            if ep % Q["log_interval"] == 0 or ep == episodes:
                n = len(recent)
                def avg(key):
                    return sum(x[key] for x in recent) / n
                if verbose:
                    print(f"--- 第 {ep} 轮汇总：平均胜率 {avg('win')*100:.1f}%   "
                          f"平均奖励 {avg('reward'):.2f}   平均波数 {avg('wave'):.2f}   "
                          f"平均 Boss击杀 {avg('boss_kills'):.2f}   "
                          f"平均金币结余 {avg('gold'):.1f} ---")
                recent = []
    finally:
        E["speed"] = old_speed
        Q["max_towers"] = old_max
    agent.trained = True
    wins = sum(1 for r in agent.history if r["win"])
    if verbose:
        print(f"=== 训练完成：Q 表 {len(agent.q)} 条，总胜率 "
              f"{wins / max(1, len(agent.history)) * 100:.1f}%，"
              f"epsilon={agent.epsilon:.3f}，alpha={agent.alpha:.3f}，gamma={agent.gamma:.3f} ===\n")
    if save_curves:
        save_training_curves(agent.history, prefix=curve_prefix)
    return agent


# ==================== 对照 / 消融 / 压力测试 ====================
METRIC_COLS = (
    ("win_rate", "通关率%"), ("avg_wave", "存活波数"), ("avg_base_hp", "剩余基地血"),
    ("avg_kills", "平均击杀"), ("kill_eff", "金币效率"), ("gold_left", "金币结余"),
    ("boss_kill_rate", "Boss击杀率%"), ("avg_boss_kills", "Boss击杀"),
    ("avg_boss_leaks", "Boss漏怪"), ("avg_towers", "平均塔数"),
)


def eval_policy(mode, episodes=20, allowed_towers=None, q_agent=None,
                max_wave=None, speed=None, max_towers=None, max_steps=None):
    """无渲染评估某策略多局，返回通关率/存活波数/剩余基地血/击杀与金币效率/Boss 击杀率。"""
    if mode == MODE_Q and q_agent is None:
        q_agent = train_q_agent(QLearningAgent(), verbose=False, save_curves=False)
    max_wave = Q["max_train_wave"] if max_wave is None else max_wave
    speed = Q["train_speed"] if speed is None else speed
    max_towers = Q["train_max_towers"] if max_towers is None else max_towers
    max_steps = Q["max_train_steps"] if max_steps is None else max_steps
    old = (E["speed"], Q["max_towers"], A["max_towers"])
    E["speed"], Q["max_towers"], A["max_towers"] = speed, max_towers, max_towers
    rows = []
    try:
        for _ in range(episodes):
            g = Game(screen=None, mode=mode, q_agent=q_agent, allowed_towers=allowed_towers)
            g.next_wave_at = 0
            steps = 0
            while not g.gameover and g.wave < max_wave and steps < max_steps:
                g.update(steps * Q["step_ms"])
                steps += 1
            rows.append({
                "win": (not g.gameover) and g.base_hp > 0,
                "wave": g.wave, "base_hp": g.base_hp,
                "kills": g.normal_kills, "spent": g.gold_spent,
                "gold": g.gold, "boss_kills": g.boss_kills,
                "boss_leaks": g.boss_leaks, "towers": len(g.towers),
            })
    finally:
        E["speed"], Q["max_towers"], A["max_towers"] = old
    n = max(1, len(rows))
    avg = lambda k: sum(r[k] for r in rows) / n
    boss_seen = sum(r["boss_kills"] + r["boss_leaks"] for r in rows)
    return {
        "episodes": len(rows),
        "win_rate": avg("win") * 100,
        "avg_wave": avg("wave"),
        "avg_base_hp": avg("base_hp"),
        "avg_kills": avg("kills"),
        "avg_spent": avg("spent"),
        "kill_eff": avg("kills") / max(1.0, avg("spent")),
        "gold_left": avg("gold"),
        "boss_kill_rate": (sum(r["boss_kills"] for r in rows) / boss_seen * 100) if boss_seen else 0.0,
        "avg_boss_kills": avg("boss_kills"),
        "avg_boss_leaks": avg("boss_leaks"),
        "avg_towers": avg("towers"),
    }


def print_metric_table(title, items):
    """打印多策略量化指标对照表；items = [(标签, 指标字典), ...]。"""
    width = max(12, max(len(label) for label, _ in items))
    print(f"\n--- {title} ---")
    print(f"{'策略':<{width}} " + " ".join(f"{name:>11}" for _, name in METRIC_COLS))
    for label, m in items:
        print(f"{label:<{width}} " + " ".join(f"{m[key]:>11.2f}" for key, _ in METRIC_COLS))


def run_experiments(episodes=20, train_episodes=120):
    """运行完整对照实验、消融实验与高波次连续 Boss 压力测试。"""
    if not pygame.get_init():
        pygame.init()
    print("\n" + "=" * 78)
    print("Stage 6 实验：对照 / 消融 / 高波次 Boss 压力测试")
    print("=" * 78)

    # 1) 训练主 Q agent（三塔）并保存训练曲线
    q_agent = QLearningAgent()
    train_q_agent(q_agent, episodes=train_episodes, verbose=False, save_curves=False)
    save_training_curves(q_agent.history, prefix="q_main")

    # 2) 对照实验：规则 AI vs Q-learning AI
    rule_m = eval_policy(MODE_AI, episodes=episodes)
    q_m = eval_policy(MODE_Q, episodes=episodes, q_agent=q_agent)
    print_metric_table("对照实验：规则 AI vs Q-learning AI",
                       [("规则 AI", rule_m), ("Q-learning AI", q_m)])

    # 3) 消融实验 A：只造箭塔 vs 三塔搭配（规则 AI，考察 Boss 防守）
    arrow_m = eval_policy(MODE_AI, episodes=episodes, allowed_towers=("arrow",))
    tri_m = eval_policy(MODE_AI, episodes=episodes, allowed_towers=TOWER_ORDER)
    print_metric_table("消融 A：只造箭塔 vs 三塔搭配（规则 AI）",
                       [("只造箭塔", arrow_m), ("三塔搭配", tri_m)])

    # 4) 消融实验 B：不同学习率 alpha 与 epsilon 衰减系数
    saved = {k: Q[k] for k in ("alpha", "alpha_end", "epsilon_decay")}
    variants = [
        ("a=0.20 e=0.98 (默认)", 0.20, 0.98),
        ("a=0.10 e=0.99 (稳/慢)", 0.10, 0.99),
        ("a=0.30 e=0.95 (快)", 0.30, 0.95),
    ]
    lr_rows = []
    try:
        for label, alpha, eps_decay in variants:
            Q["alpha"], Q["alpha_end"], Q["epsilon_decay"] = alpha, max(0.05, alpha * 0.25), eps_decay
            agent = QLearningAgent()
            train_q_agent(agent, episodes=train_episodes, verbose=False, save_curves=False)
            lr_rows.append((label, eval_policy(MODE_Q, episodes=episodes, q_agent=agent)))
    finally:
        Q.update(saved)
    print_metric_table("消融 B：不同学习率 alpha / epsilon 衰减（Q-learning）", lr_rows)

    # 5) 高波次连续 Boss 压力测试（打到第 11 波，遭遇第 5、10 波两只 Boss）
    stress_wave, stress_steps = 11, 6000
    s_rule = eval_policy(MODE_AI, episodes=5, max_wave=stress_wave, max_steps=stress_steps)
    s_q = eval_policy(MODE_Q, episodes=5, q_agent=q_agent, max_wave=stress_wave, max_steps=stress_steps)
    print_metric_table(f"高波次 Boss 压力测试（连续 {stress_wave - 1} 波，含 2 只 Boss）",
                       [("规则 AI", s_rule), ("Q-learning AI", s_q)])
    print("\n=== 实验完成：训练曲线已保存至 images/ ===")
    return {"rule": rule_m, "q": q_m, "arrow_only": arrow_m, "tri": tri_m,
            "lr": lr_rows, "stress_rule": s_rule, "stress_q": s_q}


def main():
    check_config()
    pygame.init()
    if "--experiment" in sys.argv:
        quick = "--quick" in sys.argv
        run_experiments(episodes=8 if quick else 20,
                        train_episodes=40 if quick else 120)
        pygame.quit()
        return
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Mini Tower Defense - Stage 6 (3 Towers / Curves / Experiments)")
    clock = pygame.time.Clock()
    game = Game(screen)

    while True:
        now = pygame.time.get_ticks()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            game.handle_event(event)

        game.update(now)
        game.draw(now)
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()

# ---------------- 运行方式与扩展接口 ----------------
# 运行游戏       -> python main.py（默认手动；A 键/右上角按钮切三模式；1/2/3 选塔）
# 运行全部实验   -> python main.py --experiment（快速验证加 --quick）
# 换地图 / 路径   -> 只改 CONFIG["path"]；拐角识别、建塔禁区、两套 AI 的动作空间会自动重算
# 调金币 / 塔价   -> CONFIG["gold"] 与 CONFIG["towers"][kind]["cost"]
# 增删塔种        -> CONFIG["towers"] 增项并加入 "tower_order"；动作空间/观测/曲线自动适配
# 调 Q 学习       -> CONFIG["q"] 的 alpha/gamma/epsilon 及衰减；奖励在 reward 子字典
# 换 Q 状态/动作  -> QLearningAgent.encode_state() / build_q_actions()
# 曲线图输出目录  -> CONFIG["stats"]["save_dir"]（默认 images/）
# 默认直接演示 Q  -> 把 CONFIG["default_mode"] 改成 "q"（首次进入时会自动训练并存曲线）
# 子弹 / 飞行物   -> Tower.update() 改为生成 Bullet，Bullet 命中后再扣血
# 重新开始        -> Game.reset() 已封装好，绑定一个按键事件即可
