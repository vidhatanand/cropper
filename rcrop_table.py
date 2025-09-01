# pylint: disable=c-extension-no-member,no-member,invalid-name,missing-function-docstring,missing-class-docstring
from __future__ import annotations

from typing import List, Tuple

from PyQt5 import QtCore, QtWidgets  # type: ignore

from rcrop_scene import ROIItem
from rcrop_io import sanitize_name


def _scene_rect_text(roi: ROIItem) -> str:
    r = roi.scene_rect()
    return f"({int(r.left())},{int(r.top())}) → ({int(r.right())},{int(r.bottom())})"


class ROITable(QtWidgets.QTableWidget):
    def __init__(self):
        super().__init__(0, 3)
        self.setHorizontalHeaderLabels(["Name", "Rotation", "Rect"])
        self.horizontalHeader().setStretchLastSection(True)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.setEditTriggers(
            QtWidgets.QAbstractItemView.DoubleClicked | QtWidgets.QAbstractItemView.EditKeyPressed
        )

    def add_row_for(self, roi: ROIItem):
        self.blockSignals(True)  # avoid itemChanged recursion during insert
        r = self.rowCount()
        self.insertRow(r)
        self.setItem(r, 0, QtWidgets.QTableWidgetItem(roi.name))
        self.setItem(r, 1, QtWidgets.QTableWidgetItem(str(roi.rotation)))

        rect_item = QtWidgets.QTableWidgetItem(_scene_rect_text(roi))
        rect_item.setFlags(rect_item.flags() & ~QtCore.Qt.ItemIsEditable)
        self.setItem(r, 2, rect_item)
        self.blockSignals(False)

    def to_list(self) -> List[Tuple[str, int]]:
        out: List[Tuple[str, int]] = []
        for r in range(self.rowCount()):
            nm = self.item(r, 0).text().strip() if self.item(r, 0) else f"roi{r+1}"
            try:
                rot = int(self.item(r, 1).text()) if self.item(r, 1) else 0
            except ValueError:
                rot = 0
            if rot not in (0, 90, 180, 270):
                rot = 0
            out.append((sanitize_name(nm), rot))
        return out

    def sync_from_rois(self, rois: List[ROIItem]):
        self.blockSignals(True)
        self.setRowCount(0)
        for roi in rois:
            self.add_row_for(roi)
        self.blockSignals(False)

    def update_rect_col(self, row: int, roi: ROIItem):
        self.blockSignals(True)
        it = QtWidgets.QTableWidgetItem(_scene_rect_text(roi))
        it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
        self.setItem(row, 2, it)
        self.blockSignals(False)

    def selected_rows(self) -> List[int]:
        return sorted({idx.row() for idx in self.selectedIndexes()}, reverse=True)
