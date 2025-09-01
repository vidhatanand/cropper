# pylint: disable=c-extension-no-member,no-member,invalid-name,missing-function-docstring,missing-class-docstring
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2  # type: ignore
import numpy as np  # type: ignore
from PyQt5 import QtCore, QtGui, QtWidgets  # type: ignore

from rcrop_io import IMAGE_EXTS, save_image_keep_quality


def _to_qpixmap(img: np.ndarray) -> QtGui.QPixmap:
    if img is None:
        return QtGui.QPixmap()
    if img.ndim == 2:
        h, w = img.shape
        qimg = QtGui.QImage(img.data, w, h, w, QtGui.QImage.Format_Grayscale8)
        return QtGui.QPixmap.fromImage(qimg.copy())
    if img.ndim == 3 and img.shape[2] >= 3:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # type: ignore[attr-defined]
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
        return QtGui.QPixmap.fromImage(qimg.copy())
    return QtGui.QPixmap()


def _gray_image(img: np.ndarray, rule: str) -> np.ndarray:
    if rule.lower().startswith("color"):
        return img
    if img.ndim == 2:
        return img
    b = img[:, :, 0].astype(np.float32)
    g = img[:, :, 1].astype(np.float32)
    r = img[:, :, 2].astype(np.float32)
    if "709" in rule:
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    elif "avg" in rule.lower():
        y = (r + g + b) / 3.0
    else:  # 601 default
        y = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(y, 0, 255).astype(np.uint8)


def _has_images(folder: Path) -> bool:
    if not folder.exists():
        return False
    return any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in folder.iterdir())


def _list_region_dirs(out_dir: Path) -> List[Path]:
    if not out_dir or not out_dir.exists():
        return []
    regions: List[Path] = [out_dir]  # include root
    for p in sorted(out_dir.iterdir()):
        if p.is_dir() and _has_images(p):
            regions.append(p)
    return regions


def _list_images(folder: Path) -> List[Path]:
    if not folder or not folder.exists():
        return []
    return [
        p
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]


class _Thumb(QtWidgets.QFrame):
    def __init__(self, path: Path, thumb_px: int):
        super().__init__()
        self.path = path
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.setLineWidth(1)
        self.lbl = QtWidgets.QLabel(path.name)
        self.lbl.setAlignment(QtCore.Qt.AlignCenter)
        self.img = QtWidgets.QLabel()
        self.img.setAlignment(QtCore.Qt.AlignCenter)
        self.img.setMinimumSize(thumb_px, thumb_px)
        self.img.setMaximumSize(thumb_px, thumb_px)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self.img)
        lay.addWidget(self.lbl)

    def set_pixmap(self, pm: QtGui.QPixmap, thumb_px: int):
        self.img.setMinimumSize(thumb_px, thumb_px)
        self.img.setMaximumSize(thumb_px, thumb_px)
        if not pm.isNull():
            self.img.setPixmap(
                pm.scaled(
                    thumb_px,
                    thumb_px,
                    QtCore.Qt.KeepAspectRatio,
                    QtCore.Qt.SmoothTransformation,
                )
            )
        else:
            self.img.clear()


class CropGridWidget(QtWidgets.QWidget):
    """Scrollable thumbnail grid with grayscale preview and destructive/non-destructive save."""

    def __init__(self):
        super().__init__()
        self.output_folder: Optional[Path] = None
        self.current_region: Optional[Path] = None
        self.current_rule = "Color"
        self.thumb_px = 160
        self._cols = 0

        # top controls
        self.cmb_region = QtWidgets.QComboBox()
        self.btn_refresh_regions = QtWidgets.QPushButton("Refresh")
        self.btn_pick_region = QtWidgets.QPushButton("Browse…")
        self.cmb_rule = QtWidgets.QComboBox()
        self.cmb_rule.addItems(
            ["Color", "Gray: BT.601", "Gray: BT.709", "Gray: Average"]
        )
        self.chk_overwrite = QtWidgets.QCheckBox("Overwrite originals")  # NEW
        self.chk_overwrite.setChecked(True)
        self.sld_thumb = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sld_thumb.setRange(64, 512)
        self.sld_thumb.setValue(self.thumb_px)
        self.btn_apply_save = QtWidgets.QPushButton("Apply & Save")

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Region:"))
        top.addWidget(self.cmb_region, 2)
        top.addWidget(self.btn_refresh_regions)
        top.addWidget(self.btn_pick_region)
        top.addSpacing(12)
        top.addWidget(QtWidgets.QLabel("Grayscale:"))
        top.addWidget(self.cmb_rule)
        top.addSpacing(12)
        top.addWidget(self.chk_overwrite)
        top.addSpacing(12)
        top.addWidget(QtWidgets.QLabel("Thumb:"))
        top.addWidget(self.sld_thumb)
        top.addSpacing(12)
        top.addWidget(self.btn_apply_save)

        # scrollable grid
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.grid_host = QtWidgets.QWidget()
        self.grid = QtWidgets.QGridLayout(self.grid_host)
        self.grid.setSpacing(10)
        self.grid.setContentsMargins(10, 10, 10, 10)
        self.scroll.setWidget(self.grid_host)

        root = QtWidgets.QVBoxLayout(self)
        root.addLayout(top)
        root.addWidget(self.scroll, 1)

        # events
        self.cmb_region.currentIndexChanged.connect(self.on_region_changed)
        self.btn_refresh_regions.clicked.connect(self.populate_regions)
        self.btn_pick_region.clicked.connect(self.pick_region_dir)
        self.cmb_rule.currentTextChanged.connect(self.on_rule_changed)
        self.sld_thumb.valueChanged.connect(self.on_thumb_size_changed)
        self.btn_apply_save.clicked.connect(self.on_apply_save)

        self.thumbs: List[_Thumb] = []
        self.paths: List[Path] = []

    # ---- public API ----
    def set_output_folder(self, out_dir: Optional[Path]):
        self.output_folder = out_dir
        self.populate_regions()

    # ---- internals ----
    def populate_regions(self):
        self.cmb_region.blockSignals(True)
        self.cmb_region.clear()
        if self.output_folder:
            for p in _list_region_dirs(self.output_folder):
                label = f"{p.name} (root)" if p == self.output_folder else p.name
                self.cmb_region.addItem(label, p)
        self.cmb_region.blockSignals(False)

        if self.cmb_region.count() > 0:
            # Prefer root if it has images; else the first region with images
            idx = 0
            if self.output_folder and not _list_images(self.output_folder):
                for i in range(1, self.cmb_region.count()):
                    p = self.cmb_region.itemData(i)
                    if isinstance(p, Path) and _list_images(p):
                        idx = i
                        break
            self.cmb_region.setCurrentIndex(idx)
            self.on_region_changed(idx)
        else:
            self.clear_grid()
            self.current_region = None

    def pick_region_dir(self):
        if not self.output_folder:
            QtWidgets.QMessageBox.information(
                self, "Output folder", "Set the Output folder first."
            )
            return
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Region Folder", str(self.output_folder)
        )
        if not path:
            return
        chosen = Path(path)
        try:
            chosen.relative_to(self.output_folder)
        except Exception:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid selection",
                "Please choose a folder inside the Output folder.",
            )
            return
        # add if not present
        for i in range(self.cmb_region.count()):
            if self.cmb_region.itemData(i) == chosen:
                self.cmb_region.setCurrentIndex(i)
                break
        else:
            self.cmb_region.addItem(chosen.name, chosen)
            self.cmb_region.setCurrentIndex(self.cmb_region.count() - 1)

    def clear_grid(self):
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w:
                w.setParent(None)
        self.thumbs.clear()
        self.paths.clear()
        self._cols = 0

    def on_region_changed(self, idx: int):
        data = self.cmb_region.itemData(idx)
        self.current_region = data if isinstance(data, Path) else None
        self.reload_images()

    def on_rule_changed(self, _):
        self.current_rule = self.cmb_rule.currentText()
        self.refresh_pixmaps()

    def on_thumb_size_changed(self, v: int):
        self.thumb_px = int(v)
        self.refresh_pixmaps()
        self._relayout_if_needed()

    def reload_images(self):
        self.clear_grid()
        if not self.current_region:
            return
        self.paths = _list_images(self.current_region)
        for p in self.paths:
            self.thumbs.append(_Thumb(p, self.thumb_px))
        self._relayout(force=True)
        self.refresh_pixmaps()

    def _calc_cols(self) -> int:
        avail = (
            self.scroll.viewport().width() if self.scroll.viewport() else self.width()
        )
        return max(1, int(avail // (self.thumb_px + 20)))

    def _relayout_if_needed(self):
        cols = self._calc_cols()
        if cols != self._cols:
            self._relayout(force=True)

    def _relayout(self, force: bool = False):
        cols = self._calc_cols()
        if not force and cols == self._cols:
            return
        for t in self.thumbs:
            self.grid.removeWidget(t)
        row = col = 0
        for t in self.thumbs:
            t.set_pixmap(t.img.pixmap() or QtGui.QPixmap(), self.thumb_px)
            self.grid.addWidget(t, row, col)
            col += 1
            if col >= cols:
                col = 0
                row += 1
        self._cols = cols

    def resizeEvent(self, e: QtGui.QResizeEvent) -> None:
        super().resizeEvent(e)
        self._relayout_if_needed()

    def refresh_pixmaps(self):
        if not self.paths:
            return
        rule = self.current_rule
        for t in self.thumbs:
            img = cv2.imread(str(t.path))  # type: ignore[attr-defined]
            if img is None:
                t.set_pixmap(QtGui.QPixmap(), self.thumb_px)
                continue
            if not rule.lower().startswith("color"):
                img = _gray_image(img, rule)
            pm = _to_qpixmap(img)
            t.set_pixmap(pm, self.thumb_px)

    def on_apply_save(self):
        if not self.current_region:
            QtWidgets.QMessageBox.information(
                self, "Region", "Pick a region folder first."
            )
            return

        rule = self.current_rule
        if rule.lower().startswith("color"):
            QtWidgets.QMessageBox.information(
                self, "Nothing to do", "Choose a grayscale rule to apply."
            )
            return

        overwrite = self.chk_overwrite.isChecked()
        suffix = "601" if "601" in rule else "709" if "709" in rule else "avg"

        if overwrite:
            # Confirm destructive operation
            nfiles = len(self.paths)
            resp = QtWidgets.QMessageBox.question(
                self,
                "Overwrite originals",
                f"This will overwrite {nfiles} file(s) in:\n{self.current_region}\nProceed?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if resp != QtWidgets.QMessageBox.Yes:
                return
            out_dir = self.current_region
        else:
            out_dir = self.current_region / f"_gray_{suffix}"
            out_dir.mkdir(parents=True, exist_ok=True)

        n = 0
        for p in self.paths:
            img = cv2.imread(str(p))  # type: ignore[attr-defined]
            if img is None:
                continue
            gray = _gray_image(img, rule)
            target = p if overwrite else (out_dir / p.name)
            save_image_keep_quality(target, gray)
            n += 1

        if overwrite:
            QtWidgets.QMessageBox.information(
                self, "Saved", f"Overwrote {n} image(s) in:\n{self.current_region}"
            )
        else:
            QtWidgets.QMessageBox.information(
                self, "Saved", f"Saved {n} image(s) into:\n{out_dir}"
            )

        # reflect changes in thumbnails immediately
        self.refresh_pixmaps()
