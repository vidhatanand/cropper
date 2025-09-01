# pylint: disable=c-extension-no-member,no-member,invalid-name,missing-function-docstring,missing-class-docstring
from __future__ import annotations

from typing import List, Optional

from PyQt5 import QtCore, QtGui, QtWidgets  # type: ignore


class _ROISignals(QtCore.QObject):
    geometry_changed = QtCore.pyqtSignal(object)  # emits ROIItem
    selection_changed = QtCore.pyqtSignal(object, bool)  # emits (ROIItem, selected)


class ROIItem(QtWidgets.QGraphicsRectItem):
    """Movable, selectable ROI with a signal proxy (no QObject multiple-inheritance)."""

    def __init__(self, rect: QtCore.QRectF, name: str, rotation: int):
        super().__init__(rect.normalized())
        self.name = name
        self.rotation = int(rotation) % 360
        self.sig = _ROISignals()  # composition for signals

        self.setFlag(QtWidgets.QGraphicsItem.ItemIsSelectable, True)  # type: ignore[attr-defined]
        self.setFlag(QtWidgets.QGraphicsItem.ItemIsMovable, True)
        self.setFlag(QtWidgets.QGraphicsItem.ItemSendsGeometryChanges, True)

        pen = QtGui.QPen(QtGui.QColor(0, 255, 0))
        pen.setWidth(2)
        self.setPen(pen)
        self.setZValue(2)

    def scene_rect(self) -> QtCore.QRectF:
        return self.mapRectToScene(self.rect()).normalized()

    def paint(self, painter: QtGui.QPainter, option, widget=None) -> None:
        super().paint(painter, option, widget)
        painter.save()
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 0)))
        r = self.rect().normalized()
        painter.drawText(
            QtCore.QPointF(r.left() + 6, r.top() + 16),
            f"{self.name} ({self.rotation}°)",
        )
        painter.restore()

    def to_dict(self) -> dict:
        r = self.scene_rect()  # use scene coords so dragging is captured
        return {
            "x0": int(round(r.left())),
            "y0": int(round(r.top())),
            "x1": int(round(r.right())),
            "y1": int(round(r.bottom())),
            "name": self.name,
            "rotation": int(self.rotation),
        }

    def itemChange(self, change, value):
        # keep inside image bounds when moving
        if change == QtWidgets.QGraphicsItem.ItemPositionChange and self.scene():
            new_pos = value
            r = self.rect().normalized().translated(new_pos)
            bounds = self.scene().sceneRect()
            dx = dy = 0.0
            if r.left() < bounds.left():
                dx = bounds.left() - r.left()
            if r.right() > bounds.right():
                dx = bounds.right() - r.right()
            if r.top() < bounds.top():
                dy = bounds.top() - r.top()
            if r.bottom() > bounds.bottom():
                dy = bounds.bottom() - r.bottom()
            if dx or dy:
                return QtCore.QPointF(new_pos.x() + dx, new_pos.y() + dy)

        if change in (
            QtWidgets.QGraphicsItem.ItemPositionHasChanged,
            QtWidgets.QGraphicsItem.ItemTransformHasChanged,
        ):
            self.sig.geometry_changed.emit(self)

        if change == QtWidgets.QGraphicsItem.ItemSelectedHasChanged:
            self.sig.selection_changed.emit(self, bool(value))

        return super().itemChange(change, value)


class ImageScene(QtWidgets.QGraphicsScene):
    roi_added = QtCore.pyqtSignal(object)  # ROIItem

    def __init__(self):
        super().__init__()
        self._pixitem: Optional[QtWidgets.QGraphicsPixmapItem] = None
        self._dragging = False
        self._drag_start = QtCore.QPointF()
        self._temp_rect_item: Optional[QtWidgets.QGraphicsRectItem] = None
        self.clone_mode = False
        self.clone_size: Optional[QtCore.QSizeF] = None
        self._rois: List[ROIItem] = []  # explicit bookkeeping

    # ----- image -----
    def set_image(self, pix: QtGui.QPixmap):
        self.clear()
        self._rois.clear()
        self._pixitem = self.addPixmap(pix)
        self._pixitem.setZValue(0)
        self.setSceneRect(self._pixitem.boundingRect())

    def image_loaded(self) -> bool:
        return self._pixitem is not None

    # ----- ROI management -----
    def rois(self) -> List[ROIItem]:
        return list(self._rois)

    def add_roi(self, rect: QtCore.QRectF, name: str, rotation: int) -> ROIItem:
        item = ROIItem(rect, name, rotation)
        self.addItem(item)
        self._rois.append(item)
        self.roi_added.emit(item)
        return item

    def remove_roi_indices(self, indices: List[int]) -> None:
        for idx in sorted(set(indices), reverse=True):
            if 0 <= idx < len(self._rois):
                it = self._rois.pop(idx)
                self.removeItem(it)

    def clear_rois(self) -> None:
        for it in self._rois:
            self.removeItem(it)
        self._rois.clear()

    # ----- input -----
    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == QtCore.Qt.Key_Escape and self._temp_rect_item:
            self.removeItem(self._temp_rect_item)
            self._temp_rect_item = None
            self._dragging = False
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event: QtWidgets.QGraphicsSceneMouseEvent) -> None:
        if not self.image_loaded():
            return super().mousePressEvent(event)
        if event.button() == QtCore.Qt.LeftButton:
            if self.clone_mode and self.clone_size is not None:
                tl = event.scenePos()
                r = QtCore.QRectF(tl, self.clone_size).normalized()
                r = r.intersected(self.sceneRect())
                self.add_roi(r, f"roi{len(self._rois)+1}", 0)
                return
            self._dragging = True
            self._drag_start = event.scenePos()
            self._temp_rect_item = self.addRect(
                QtCore.QRectF(self._drag_start, self._drag_start),
                QtGui.QPen(QtGui.QColor(0, 255, 0), 1, QtCore.Qt.DashLine),
            )
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtWidgets.QGraphicsSceneMouseEvent) -> None:
        if self._dragging and self._temp_rect_item is not None:
            r = QtCore.QRectF(self._drag_start, event.scenePos()).normalized()
            r = r.intersected(self.sceneRect())
            self._temp_rect_item.setRect(r)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtWidgets.QGraphicsSceneMouseEvent) -> None:
        if self._dragging and self._temp_rect_item is not None:
            r = self._temp_rect_item.rect().normalized()
            self.removeItem(self._temp_rect_item)
            self._temp_rect_item = None
            self._dragging = False
            if r.width() >= 2 and r.height() >= 2:
                self.add_roi(r, f"roi{len(self._rois)+1}", 0)
                self.clone_size = r.size()
        super().mouseReleaseEvent(event)
