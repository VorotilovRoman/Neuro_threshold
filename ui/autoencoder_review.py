"""Aligned saved AE experiment planes with shared zoom and pan."""
from PyQt5.QtCore import Qt,QTimer
from PyQt5.QtWidgets import QDialog,QGridLayout,QLabel,QPushButton,QVBoxLayout
from ui.image_view import SmartGraphicsViewNew
from ui.image_conversion import numpy_to_qpixmap


def show_comparison(owner, title, images):
    dialog=QDialog(owner)
    dialog.setWindowTitle(title)
    dialog.resize(1150,760)
    layout=QVBoxLayout(dialog)
    layout.addWidget(QLabel('Совпадение масок: зелёный — TP, красный — FP, синий — FN.'))
    grid=QGridLayout()
    layout.addLayout(grid)
    views=[]
    state={'moving':False,'queued':False}

    def synchronize(source):
        if state['moving']:
            return
        state['moving']=True
        try:
            center=source.mapToScene(source.viewport().rect().center())
            for view in views:
                if view is source:continue
                view.setTransform(source.transform())
                view.centerOn(center)
        finally:
            state['moving']=False

    class LinkedView(SmartGraphicsViewNew):
        def wheelEvent(self,event):
            super().wheelEvent(event)
            synchronize(self)

        def scrollContentsBy(self,dx,dy):
            super().scrollContentsBy(dx,dy)
            if self in views and not state['moving'] and not state['queued']:
                state['queued']=True
                def update():
                    state['queued']=False
                    synchronize(self)
                QTimer.singleShot(0,update)

    titles=('Исходный снимок','Реконструкция','ROI','Карта ошибки','Эталон','TP / FP / FN по пикселям')
    for index,(caption,array) in enumerate(zip(titles,images)):
        row,col=divmod(index,3)
        label=QLabel(caption)
        label.setAlignment(Qt.AlignCenter)
        grid.addWidget(label,2*row,col)
        if array is None:
            grid.addWidget(QLabel('Эталон отсутствует'),2*row+1,col)
            continue
        view=LinkedView()
        view.setMinimumSize(180,150)
        grid.addWidget(view,2*row+1,col)
        views.append(view)
        view.set_pixmap(numpy_to_qpixmap(array),preserve_view=False)

    def reset():
        if views:
            views[0].reset_view()
            synchronize(views[0])
    button=QPushButton('Вписать снимок')
    button.clicked.connect(reset)
    layout.addWidget(button)
    QTimer.singleShot(0,reset)
    dialog.exec_()
