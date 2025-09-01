# pylint: disable=c-extension-no-member,no-member,invalid-name,missing-function-docstring,missing-class-docstring
from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtWidgets  # type: ignore

class ZoomableView(QtWidgets.QGraphicsView):
    """Wheel zoom (under mouse), Fit and 1:1; allows zooming well below 1:1."""
    def __init__(self, scene: QtWidgets.QGraphicsScene):
        super().__init__(scene)
        self.setRenderHints(
            QtGui.QPainter.Antialiasing
            | QtGui.QPainter.TextAntialiasing
            | QtGui.QPainter.SmoothPixmapTransform
        )
        self.setDragMode(QtWidgets.QGraphicsView.RubberBandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self._scale = 1.0
        self._min_scale = 0.02
        self._max_scale = 50.0

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        angle = event.angleDelta().y()
        step = 1.25 if not (event.modifiers() & QtCore.Qt.ShiftModifier) else 1.10
        factor = step if angle > 0 else 1.0 / step
        self.zoom_by(factor)

    def zoom_by(self, factor: float) -> None:
        new_scale = max(self._min_scale, min(self._max_scale, self._scale * factor))
        factor = new_scale / self._scale
        self._scale = new_scale
        self.scale(factor, factor)

    def zoom_reset(self) -> None:
        self.resetTransform()
        self._scale = 1.0

    def zoom_fit(self) -> None:
        self.zoom_reset()
        if self.scene() and self.scene().sceneRect().isValid():
            self.fitInView(self.scene().sceneRect(), QtCore.Qt.KeepAspectRatio)
            self._scale = self.transform().m11()
