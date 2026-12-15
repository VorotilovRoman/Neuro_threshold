"""Read-only SAHI examples using the common image view and navigation."""
from pathlib import Path

from PyQt5.QtCore import Qt, QPointF
from PyQt5.QtGui import QPen, QPolygonF
from PyQt5.QtWidgets import QDialog,QVBoxLayout,QLabel,QGraphicsRectItem,QGraphicsPolygonItem

from ui.data_controls import DataControlsWidget
from ui.pair_validation_dialog_new import AutoFitReviewView,_to_qpixmap
from utils_new.import_export.images import read_image_with_fallback
from utils_new.images.processing import ImageStats
from utils_new.annotations import Annotation,ImageSize,to_legacy


class SahiPreviewDialog(QDialog):
    def __init__(self,payload,parent=None):
        super().__init__(parent)
        self.payload=payload;self.entries=payload['coco']['images'];self.index=0;self.red_items=[]
        self.setWindowTitle('Предпросмотр SAHI — до генерации датасета')
        self.setAttribute(Qt.WA_DeleteOnClose);self.resize(1100,820)
        self.finished.connect(lambda _:payload['resource'].cleanup())
        layout=QVBoxLayout(self)
        params=payload['parameters']
        note=QLabel(f"Тайл {params['slice_size']} px · перекрытие {params['overlap']:.0%} · мин. доля объекта {params['min_area_ratio']:g}. "
            'Это примеры нарезки. Окончательный split и случайный отбор фона выполняются при генерации всего набора.')
        note.setWordWrap(True);layout.addWidget(note)
        self.nav=DataControlsWidget(source_actions=(),navigation=True)
        self.nav._resize_cb.hide();self.nav.set_resize_checked(False)
        self.nav._prev_btn.setAutoDefault(False);self.nav._next_btn.setAutoDefault(False)
        self.nav.prev.connect(lambda:self.select(self.index-1));self.nav.next.connect(lambda:self.select(self.index+1))
        self.nav.goto_page.connect(lambda page:self.select(page-1));layout.addWidget(self.nav)
        self.title=QLabel();self.title.setWordWrap(True);layout.addWidget(self.title)
        self.status=QLabel();self.status.setWordWrap(True);layout.addWidget(self.status)
        self.view=AutoFitReviewView(self);self.view.label_mode='all';layout.addWidget(self.view,1)
        legend=QLabel('Цветные контуры — аннотации, прошедшие фильтр. Красный пунктир — отброшенные фрагменты или невыбранные классы. '
                     + ' · '.join(f"{c['id']}: {c['name']}" for c in payload['coco']['categories']))
        legend.setWordWrap(True);layout.addWidget(legend)
        self.select(0)

    def select(self,index):
        if not self.entries:return
        self.index=max(0,min(len(self.entries)-1,index));entry=self.entries[self.index]
        for item in self.red_items:
            self.view.scene.removeItem(item)
        self.red_items=[]
        image=read_image_with_fallback(Path(self.payload['root'])/entry['file_name'])
        if image is None:
            self.status.setText('Не удалось прочитать временный пример. Запустите предпросмотр заново.')
            return
        self.view.set_pixmap(_to_qpixmap(ImageStats.to_bgr3(image)))
        size=ImageSize(entry['width'],entry['height']);values=[]
        for ann in self.payload['coco']['annotations']:
            if ann['image_id']!=entry['id']:continue
            x,y,w,h=ann['bbox']
            if ann.get('segmentation'):
                for flat in ann['segmentation']:
                    points = list(zip(flat[::2], flat[1::2]))
                    values.append(to_legacy(Annotation('segment', ann['category_id'], points), size))
            else:
                values.append(to_legacy(Annotation('detect',ann['category_id'],[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]),size))
        self.view.set_annotations(values,size.width,size.height)
        for ann in entry.get('discarded',[]):
            x,y,w,h=ann['bbox']
            if ann.get('segmentation'):
                flat = ann['segmentation'][0]
                item = QGraphicsPolygonItem(QPolygonF([QPointF(x,y) for x,y in zip(flat[::2],flat[1::2])]))
            else:
                item=QGraphicsRectItem(x,y,w,h)
            pen=QPen(Qt.red,2,Qt.DashLine);pen.setCosmetic(True);item.setPen(pen);item.setZValue(50)
            self.view.scene.addItem(item);self.red_items.append(item)
        descriptions=dict(object='Тайл без потерянных меток.',background='Подтверждённый фон; окончательный отбор фона — при генерации.',
                          excluded='Тайл будет исключён: есть объекты без меток.',unsafe='Внимание: защита отключена, есть объекты без меток.')
        state=entry['preview_status']
        self.status.setText(descriptions[state]+f" Объектов после порога: {len(values)}; отброшенных: {entry['dropped_fragments']}; "
                            f"невыбранных объектов: {entry['ignored_objects']}.")
        self.status.setStyleSheet('color: #b91c1c; font-weight: bold;' if state in ('excluded','unsafe') else 'color: #15803d;')
        self.title.setText(f"{Path(entry['source_file']).name} · область {entry['crop_bbox']} · {size.width} × {size.height} px")
        self.nav.set_current_index(self.index,len(self.entries));self.view.fit_image()

    def closeEvent(self,event):
        self.payload['resource'].cleanup()
        super().closeEvent(event)
