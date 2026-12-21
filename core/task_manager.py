"""后台任务管理：把耗时操作放到 QThread，通过信号回传进度与结果。

第一阶段（V0.1）仅提供通用工作线程骨架；V0.3 的特征提取任务在此基础上接入。
"""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QThread, Signal


class FunctionWorker(QThread):
    """在后台线程执行一个无参可调用对象。"""

    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], Any], parent=None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            result = self._fn()
        except Exception as exc:  # noqa: BLE001 - 错误信息需回传界面
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.succeeded.emit(result)
