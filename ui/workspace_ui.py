"""Small shared presentation helpers; processing and action handlers stay in tabs."""
from PyQt5.QtCore import QObject, QEvent, QSignalBlocker, Qt
from PyQt5.QtWidgets import QAbstractItemView, QCheckBox


def set_panel_visible(button, panel, noun, visible):
    """Keep the existing toggle callable, caption and panel state consistent."""
    panel.setVisible(bool(visible))
    _sync_toggle(button, panel, noun)


def _sync_toggle(button, panel, noun):
    shown = not panel.isHidden()
    blocker = QSignalBlocker(button)
    button.setChecked(shown)
    caption = ('Показать ' if isinstance(button, QCheckBox) else 'Скрыть ' if shown else 'Показать ') + noun
    button.setText(('▼' if shown else '▶') if button.property('compactPanelToggle') else caption)
    button.setAccessibleName(caption)
    del blocker


class _PanelToggle(QObject):
    def __init__(self, button, panel, noun):
        super().__init__(button)
        self.button, self.panel, self.noun = button, panel, noun
        button.setCheckable(True)
        button.setToolTip('Показать или скрыть ' + noun + '. Содержимое сохраняется.')
        button.toggled.connect(lambda checked: set_panel_visible(button, panel, noun, checked))
        panel.installEventFilter(self)
        _sync_toggle(button, panel, noun)

    def eventFilter(self, watched, event):
        if watched is getattr(self, 'panel', None) and event.type() in (QEvent.ShowToParent, QEvent.HideToParent):
            _sync_toggle(self.button, self.panel, self.noun)
        return False


def bind_panel_toggle(button, panel, noun, *, compact=False):
    """Share disclosure UI without disconnecting existing slots or losing content."""
    button.setProperty('compactPanelToggle', compact)
    if not hasattr(button, '_panel_toggle'):
        button._panel_toggle = _PanelToggle(button, panel, noun)
    return button._panel_toggle


def configure_item_view(view, hint=None):
    """Improve long rows without changing order, selection, editing or models."""
    view.setAlternatingRowColors(True)
    view.setTextElideMode(Qt.ElideMiddle)
    view.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
    if hint:
        view.setToolTip(hint)


def describe_tabs(tabs, descriptions):
    """Keep existing pages; expose full titles and their purpose on hover."""
    tabs.setUsesScrollButtons(True)
    for index in range(tabs.count()):
        caption = tabs.tabText(index)
        tabs.setTabToolTip(index, descriptions.get(caption, caption))
