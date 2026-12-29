# 基于 Pygame 的 2D 简易塔防自动部署 AI

## 项目简介

本项目实现了一个包含金钱系统、三种防御塔、Boss 怪物、规则式 AI 和 Q-learning 强化学习 AI 的 2D 塔防游戏。项目支持手动游玩、规则 AI 自动防守和 Q-learning 自动训练，并提供对照实验、消融实验及训练曲线生成功能。

## 运行环境

- Python 3.9 及以上版本
- Pygame 2.1.0 及以上版本

## 安装依赖

```bash
pip install -r requirements.txt
```

## 启动游戏

```bash
python main.py
```

## 操作说明

- 鼠标左键：在合法位置放置当前选中的防御塔。
- 数字键 1：选择箭塔。
- 数字键 2：选择重炮塔。
- 数字键 3：选择速射塔。
- A 键或右上角按钮：在手动模式、规则 AI 模式和 Q-learning 模式之间切换。

## 实验模式

运行完整对照实验、消融实验和 Boss 压力测试：

```bash
python main.py --experiment
```

快速运行实验：

```bash
python main.py --experiment --quick
```

训练曲线会自动保存到 `images/` 目录。

## 主要功能

1. 普通怪物、Boss 怪物和多波次生成机制。
2. 金币收入、防御塔造价和金币不足校验。
3. 箭塔、重炮塔、速射塔三种防御塔。
4. 规则式 AI 自动选择建塔位置和塔种。
5. Q-learning 强化学习训练、Q 表更新和奖励统计。
6. 规则 AI 与 Q-learning AI 的对照实验。
7. 单塔种与多塔种搭配的消融实验。
8. 不同学习率和探索率衰减参数的对比实验。
9. 高波次连续 Boss 压力测试。
10. 训练奖励曲线和通关率曲线输出。

## 配置说明

游戏参数集中在 `main.py` 顶部的 `CONFIG` 字典中，包括地图路径、怪物血量、波次数量、金币、防御塔属性、Boss 属性、Q-learning 参数和奖励函数等。

## 注意事项

请在项目根目录执行启动命令。如果出现 `ModuleNotFoundError: No module named 'pygame'`，请先执行：

```bash
pip install -r requirements.txt
```
