# pylint: disable=c-extension-no-member,no-member,invalid-name,missing-function-docstring,missing-class-docstring,line-too-long
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2  # type: ignore
from PyQt5 import QtCore, QtGui, QtWidgets  # type: ignore

from rcrop_scene import ImageScene, ROIItem
from rcrop_table import ROITable
from rcrop_view import ZoomableView
from rcrop_grid import CropGridWidget
from rcrop_io import sanitize_name, rotate_np, list_images, save_image_keep_quality


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ROI Cropper (PyQt5)")
        self.resize(1280, 860)

        self.base_image_path: Optional[Path] = None
        self.input_folder: Optional[Path] = None
        self.output_folder: Optional[Path] = None
        self._syncing_selection = False
        self._loading_boxes = False  # NEW: suppress prompts when loading JSON

        # ---- annotate page ----
        self.scene = ImageScene()
        self.view = ZoomableView(self.scene)
        self.tbl = ROITable()
        self.btn_delete = QtWidgets.QPushButton("Delete Selected")
        self.btn_clear = QtWidgets.QPushButton("Clear All")
        self.chk_clone = QtWidgets.QCheckBox("Clone Last ROI (click to stamp)")
        self.lbl_paths = QtWidgets.QLabel("Base: —   In: —   Out: —")
        self.lbl_paths.setWordWrap(True)

        dock = QtWidgets.QDockWidget("ROIs", self)
        dock.setAllowedAreas(
            QtCore.Qt.RightDockWidgetArea | QtCore.Qt.LeftDockWidgetArea
        )
        dock_widget = QtWidgets.QWidget()
        dock.setWidget(dock_widget)
        vbox = QtWidgets.QVBoxLayout(dock_widget)
        vbox.addWidget(self.tbl)
        vbox.addWidget(self.chk_clone)
        vbox.addWidget(self.btn_delete)
        vbox.addWidget(self.btn_clear)
        vbox.addWidget(self.lbl_paths)

        # assemble annotate page
        annotate_page = QtWidgets.QWidget()
        ann_layout = QtWidgets.QVBoxLayout(annotate_page)
        ann_layout.setContentsMargins(0, 0, 0, 0)
        ann_layout.addWidget(self.view)

        # ---- grid page ----
        self.grid_widget = CropGridWidget()

        # ---- stacked ----
        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(annotate_page)  # index 0
        self.stack.addWidget(self.grid_widget)  # index 1
        self.setCentralWidget(self.stack)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)

        # ---- toolbar ----
        tb = self.addToolBar("Main")
        act_base = tb.addAction("Base Image")
        act_load_boxes = tb.addAction("Load Boxes")
        act_save_boxes = tb.addAction("Save Boxes")
        tb.addSeparator()
        act_in = tb.addAction("Input Folder")
        act_out = tb.addAction("Output Folder")
        tb.addSeparator()
        act_process = tb.addAction("Process")
        tb.addSeparator()
        act_zoom_in = tb.addAction("Zoom +")
        act_zoom_out = tb.addAction("Zoom −")
        act_fit = tb.addAction("Fit")
        act_reset = tb.addAction("1:1")
        tb.addSeparator()
        act_view_annotate = tb.addAction("Annotate View")
        act_view_grid = tb.addAction("Grid View")

        act_zoom_in.setShortcut(QtGui.QKeySequence.ZoomIn)
        act_zoom_out.setShortcut(QtGui.QKeySequence.ZoomOut)
        act_fit.setShortcut("F")
        act_reset.setShortcut("1")
        act_view_annotate.setShortcut("A")
        act_view_grid.setShortcut("G")

        self.statusBar().showMessage("Select a Base Image to begin.")

        # connections
        act_base.triggered.connect(self.choose_base_image)
        act_in.triggered.connect(self.choose_input_folder)
        act_out.triggered.connect(self.choose_output_folder)
        act_save_boxes.triggered.connect(self.save_boxes_json)
        act_load_boxes.triggered.connect(self.load_boxes_json)
        act_process.triggered.connect(self.process_batch)
        act_zoom_in.triggered.connect(lambda: self.view.zoom_by(1.25))
        act_zoom_out.triggered.connect(lambda: self.view.zoom_by(1.0 / 1.25))
        act_fit.triggered.connect(self.view.zoom_fit)
        act_reset.triggered.connect(self.view.zoom_reset)
        act_view_annotate.triggered.connect(lambda: self.stack.setCurrentIndex(0))
        act_view_grid.triggered.connect(self.show_grid_view)

        self.btn_delete.clicked.connect(self.delete_selected)
        self.btn_clear.clicked.connect(self.clear_all)
        self.chk_clone.toggled.connect(self.on_clone_toggled)
        self.scene.roi_added.connect(self.on_roi_added)
        self.tbl.itemChanged.connect(self.on_table_item_changed)
        self.tbl.selectionModel().currentRowChanged.connect(self.on_row_selected)

    # ----- paths -----
    def refresh_paths_label(self):
        base = str(self.base_image_path) if self.base_image_path else "—"
        inf = str(self.input_folder) if self.input_folder else "—"
        outf = str(self.output_folder) if self.output_folder else "—"
        self.lbl_paths.setText(f"Base: {base}\nIn: {inf}\nOut: {outf}")

    def choose_base_image(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Base Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if not path:
            return
        self.base_image_path = Path(path)
        pix = QtGui.QPixmap(str(self.base_image_path))
        if pix.isNull():
            QtWidgets.QMessageBox.critical(self, "Error", "Failed to load image.")
            self.base_image_path = None
            return
        self.scene.set_image(pix)
        self.tbl.setRowCount(0)
        self.refresh_paths_label()
        self.statusBar().showMessage("Base image loaded. Draw boxes with mouse.")
        self.view.zoom_reset()
        self.view.zoom_fit()

    def choose_input_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Input Folder")
        if not path:
            return
        self.input_folder = Path(path)
        self.refresh_paths_label()

    def choose_output_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if not path:
            return
        self.output_folder = Path(path)
        self.refresh_paths_label()
        # let grid know where to look for region folders
        self.grid_widget.set_output_folder(self.output_folder)

    # ----- ROI events -----
    def _connect_roi_signals(self, roi: ROIItem):
        roi.sig.geometry_changed.connect(self.on_roi_geometry_changed)
        roi.sig.selection_changed.connect(self.on_roi_selection_changed)

    def on_roi_added(self, roi: ROIItem):
        """Called whenever an ROI is added to the scene (drawn or loaded)."""
        if self._loading_boxes:
            # silent: no popups; just connect + add to table
            self._connect_roi_signals(roi)
            self.tbl.add_row_for(roi)
            self.scene.update()
            return

        # interactive add (user drew a new ROI): ask once
        name, ok = QtWidgets.QInputDialog.getText(
            self, "ROI Name", "Name:", text=roi.name
        )
        if ok:
            roi.name = sanitize_name(name) or roi.name
        rotation, ok2 = QtWidgets.QInputDialog.getItem(
            self, "ROI Rotation", "Rotation:", ["0", "90", "180", "270"], editable=False
        )
        if ok2:
            roi.rotation = int(rotation)
        self._connect_roi_signals(roi)
        self.tbl.add_row_for(roi)
        self.scene.update()

    def on_roi_geometry_changed(self, roi: ROIItem):
        try:
            idx = self.scene.rois().index(roi)
        except ValueError:
            return
        self.tbl.update_rect_col(idx, roi)

    def on_roi_selection_changed(self, roi: ROIItem, selected: bool):
        if self._syncing_selection:
            return
        try:
            idx = self.scene.rois().index(roi)
        except ValueError:
            return
        if selected:
            self._syncing_selection = True
            self.tbl.selectRow(idx)
            self.view.ensureVisible(roi)
            self._syncing_selection = False

    def on_row_selected(self, current: QtCore.QModelIndex, _prev: QtCore.QModelIndex):
        if self._syncing_selection:
            return
        r = current.row()
        rois = self.scene.rois()
        if 0 <= r < len(rois):
            self._syncing_selection = True
            for i, it in enumerate(rois):
                it.setSelected(i == r)
            self.view.ensureVisible(rois[r])
            self._syncing_selection = False

    def on_table_item_changed(self, item: QtWidgets.QTableWidgetItem):
        r = item.row()
        rois = self.scene.rois()
        if r < 0 or r >= len(rois):
            return
        roi = rois[r]
        if item.column() == 0:
            roi.name = sanitize_name(item.text())
        elif item.column() == 1:
            try:
                rot = int(item.text())
            except ValueError:
                rot = 0
            roi.rotation = rot if rot in (0, 90, 180, 270) else 0
            self.tbl.blockSignals(True)
            item.setText(str(roi.rotation))
            self.tbl.blockSignals(False)
        self.tbl.update_rect_col(r, roi)
        self.scene.update()

    def delete_selected(self):
        rows = self.tbl.selected_rows()
        self.scene.remove_roi_indices(rows)
        for r in rows:
            self.tbl.removeRow(r)
        self.scene.update()

    def clear_all(self):
        self.scene.clear_rois()
        self.tbl.setRowCount(0)
        self.scene.update()

    def on_clone_toggled(self, checked: bool):
        self.scene.clone_mode = checked
        self.statusBar().showMessage(
            "Clone mode ON: click to stamp" if checked else "Clone mode OFF"
        )

    # ----- Save / Load boxes -----
    def save_boxes_json(self):
        if not self.scene.image_loaded():
            QtWidgets.QMessageBox.warning(self, "No Image", "Load a base image first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Boxes JSON", "boxes.json", "JSON (*.json)"
        )
        if not path:
            return
        img_h = int(self.scene.sceneRect().height())
        img_w = int(self.scene.sceneRect().width())
        for (nm, rt), roi in zip(self.tbl.to_list(), self.scene.rois()):
            roi.name = nm
            roi.rotation = rt
        data = {
            "image_shape": [img_h, img_w],
            "boxes": [roi.to_dict() for roi in self.scene.rois()],
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.statusBar().showMessage(f"Saved {len(self.scene.rois())} ROI(s) → {path}")

    def load_boxes_json(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load Boxes JSON", "", "JSON (*.json)"
        )
        if not path:
            return
        if not self.scene.image_loaded():
            QtWidgets.QMessageBox.warning(self, "No Image", "Load a base image first.")
            return
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.clear_all()

        h = int(self.scene.sceneRect().height())
        w = int(self.scene.sceneRect().width())
        js_h, js_w = list(map(int, data.get("image_shape", [h, w])))
        if [js_h, js_w] != [h, w]:
            QtWidgets.QMessageBox.information(
                self,
                "Shape Mismatch",
                "Warning: JSON image_shape differs from current base image. ROIs may not align.",
            )

        # Silent add (no popups)
        self._loading_boxes = True
        for i, b in enumerate(data.get("boxes", []), start=1):
            x0 = int(b.get("x0", 0))
            y0 = int(b.get("y0", 0))
            x1 = int(b.get("x1", 0))
            y1 = int(b.get("y1", 0))
            name = sanitize_name(str(b.get("name", f"roi{i}")))
            rot = int(b.get("rotation", 0)) % 360
            rect = QtCore.QRectF(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1))
            self.scene.add_roi(rect, name, rot)  # on_roi_added handles table & signals
        self._loading_boxes = False

        self.statusBar().showMessage(f"Loaded {len(self.scene.rois())} ROI(s).")

    # ----- Process -----
    def process_batch(self):
        if not self.input_folder or not self.output_folder:
            QtWidgets.QMessageBox.warning(
                self, "Set Folders", "Choose Input and Output folders first."
            )
            return
        if not self.base_image_path:
            QtWidgets.QMessageBox.warning(
                self, "Base Image", "Choose a Base Image first."
            )
            return
        rois = self.scene.rois()
        if not rois:
            QtWidgets.QMessageBox.warning(self, "No ROIs", "Add at least one ROI.")
            return

        # sync edits
        for (nm, rt), roi in zip(self.tbl.to_list(), rois):
            roi.name = nm
            roi.rotation = rt

        base = cv2.imread(str(self.base_image_path))  # type: ignore[attr-defined]
        if base is None:
            QtWidgets.QMessageBox.critical(self, "Error", "Failed to read base image.")
            return
        base_h, base_w = base.shape[:2]

        files = list_images(self.input_folder)
        if not files:
            QtWidgets.QMessageBox.information(
                self, "No Images", "No images found in input folder."
            )
            return

        warned = False
        saved = 0
        for f in files:
            img = cv2.imread(str(f))  # type: ignore[attr-defined]
            if img is None:
                continue
            h, w = img.shape[:2]
            if (h, w) != (base_h, base_w) and not warned:
                QtWidgets.QMessageBox.information(
                    self,
                    "Size Warning",
                    f"Image '{f.name}' differs from base image size ({w}x{h} vs {base_w}x{base_h}). Crops may misalign.",
                )
                warned = True

            for roi in rois:
                d = roi.to_dict()
                x0, y0, x1, y1 = d["x0"], d["y0"], d["x1"], d["y1"]
                x0 = max(0, min(x0, w - 1))
                x1 = max(0, min(x1, w))
                y0 = max(0, min(y0, h - 1))
                y1 = max(0, min(y1, h))
                if x1 <= x0 or y1 <= y0:
                    continue
                crop = img[y0:y1, x0:x1]
                crop = rotate_np(crop, d.get("rotation", 0))
                out_dir = Path(self.output_folder) / sanitize_name(d.get("name", "roi"))
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f.name
                save_image_keep_quality(out_path, crop)
                saved += 1

        QtWidgets.QMessageBox.information(
            self, "Done", f"Saved {saved} crop(s) to\n{self.output_folder}"
        )
        # after processing, jump to Grid so you can inspect results quickly
        self.show_grid_view()

    # ----- Grid -----
    def show_grid_view(self):
        if not self.output_folder:
            QtWidgets.QMessageBox.information(
                self, "Output folder", "Choose an Output Folder first."
            )
            return
        self.grid_widget.set_output_folder(self.output_folder)
        self.stack.setCurrentIndex(1)


def main():
    app = QtWidgets.QApplication([])
    w = MainWindow()
    w.show()
    app.exec_()


if __name__ == "__main__":
    main()
