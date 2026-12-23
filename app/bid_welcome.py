"""One-click, non-modal introduction in the existing passive overlay."""

import json

from decision.bid_preference import LABELS


def needs_choice(path):
    # Read the persisted value before defaults are applied. This also
    # preserves choices imported from a previous installation.
    try:
        saved = json.loads(path.read_text(encoding="utf8"))
        return saved.get("bidPreference") not in LABELS
    except (OSError, ValueError, AttributeError, TypeError):
        return True


def visible(viewer):
    return (
        viewer.welcome
        and not viewer.rounds.active
        and not viewer.rounds.candidate
        and not viewer.strip.menu
        and not viewer.latest.get("phase")
        and not viewer.latest.get("archiveWarning")
        and viewer.latest.get("mode") != "done"
        and not viewer.note
        and not viewer.feed.error
        and viewer.latest.get("title")
        in ("等待《绝区零》", "等待切回游戏", "已连接游戏", "等待下一局", "已暂停")
    )


def paint(scale, hover=None):
    from hud import HUD, ASH, WHITE, YELLOW, AQUA

    ui = HUD(expanded=True, hover=hover)
    ui.logo(21, 19)
    ui.txt(42, 19, "拍卖助手", 14, WHITE)
    ui.txt(114, 19, "／  首次设置", 13, YELLOW)
    ui.button(456, 6, 135, ("welcome", "skip"), "跳过，使用默认")
    ui.button(598, 6, 28, "exit", "", "exit", alert=True)
    ui.well(6, 36, 626, 298, 10, ("#26262a", "#101012"))
    ui.txt(23, 63, "终拍时，你更看重什么？", 21, WHITE, "bold", 580)
    ui.txt(23, 91, "只调整出价上限，不改变货值估计。点击一个选项即可开始。", 13, ASH)
    details = {
        "return": ("愿意接受较大的盈亏波动，", "争取多拿高价值的箱子。"),
        "balanced": ("货值不确定时少出一些，", "兼顾收益和波动。"),
        "steady": ("更早停手，减少大亏风险，", "也可能错过大赚的机会。"),
    }
    for i, (mode, label) in enumerate(LABELS.items()):
        left = 19 + 201 * i
        key = ("welcome", mode)
        colour = YELLOW if mode == "return" else AQUA
        ui.rect(left, 112, left + 192, 245, colour if hover == key else "#505055", 10)
        ui.rect(left + 1, 113, left + 191, 244, ("#37373c", "#1a1a1e"), 9)
        ui.txt(left + 13, 135, label, 17, colour)
        if mode == "return":
            ui.txt(left + 175, 135, "默认", 12, YELLOW, "bold", 50, "r")
        for j, line in enumerate(details[mode]):
            ui.txt(left + 13, 162 + j * 20, line, 13, WHITE, "bold", 168)
        ui.button(
            left + 11, 204, 170, key, "选择" + label, active=mode == "return", h=29
        )
        ui.buttons[-1] = (left, 112, 192, 133, key)
    ui.txt(
        23,
        272,
        "没拍到也要承担已付的线索费和入场费。以后可在「设置 → 终拍偏好」中更改。",
        13,
        ASH,
    )
    return ui.finish(scale), ui.buttons


def present(strip):
    key = ("welcome", strip.s, strip.over)
    if strip.last != key:
        strip.stop_motion()
        strip.last = key
        strip.data = {}
        strip.present(*paint(strip.s, strip.over))


def select(viewer, key):
    if not (isinstance(key, tuple) and key[0] == "welcome"):
        return False
    if viewer.welcome:
        mode = "return" if key[1] == "skip" else key[1]
        if mode in LABELS:
            viewer.choose("bidPreference", mode)
    return True
