# -*- coding: utf-8 -*-
"""在 IDLE 里真实运行一次脚本，截取窗口图，作为报告里的运行截图。"""
import os
import subprocess
import sys
import time

import win32con
import win32gui
from PIL import ImageGrab

import common as C

TARGET = "baselines.py"


def find_window():
    hits = []

    def cb(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            title = win32gui.GetWindowText(hwnd)
            if TARGET in title or "IDLE" in title:
                hits.append((hwnd, title))
        return True

    win32gui.EnumWindows(cb, None)
    return hits


def main():
    py = sys.executable
    script = os.path.join(C.ROOT, "src", "baselines.py")
    proc = subprocess.Popen([py, "-m", "idlelib", script])
    time.sleep(10)

    hits = find_window()
    print("windows:", hits)
    if not hits:
        raise SystemExit("没找到 IDLE 窗口")
    hwnd = hits[0][0]
    win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
    win32gui.SetForegroundWindow(hwnd)
    time.sleep(1.5)

    import win32com.client
    sh = win32com.client.Dispatch("WScript.Shell")
    sh.SendKeys("{F5}")
    time.sleep(18)

    hits = find_window()
    hwnd = hits[0][0]
    win32gui.SetForegroundWindow(hwnd)
    time.sleep(0.8)
    rect = win32gui.GetWindowRect(hwnd)
    l, t, r, b = rect
    img = ImageGrab.grab(bbox=(l + 8, t + 8, r - 8, b - 8))
    out = os.path.join(C.FIG, "fig7_run.png")
    img.save(out)
    print("saved", out, img.size, rect)
    time.sleep(1)
    try:
        proc.terminate()
    except Exception:
        pass


if __name__ == "__main__":
    main()
