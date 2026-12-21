"""Small shared presentation helpers; processing and action handlers stay in tabs."""
from PyQt5.QtCore import QObject, QEvent, QSignalBlocker, Qt
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QGridLayout, QLabel, QPushButton,
                             QSizePolicy, QToolButton, QVBoxLayout, QWidget)


# Process starters and toolbar output actions share the same contrast and states.
GREEN_ACTION = "background: #15803d; color: white; border: 1px solid #166534; border-radius: 4px; padding: 4px 6px;"
DISABLED_ACTION = "background: #e5e7eb; color: #4b5563; border: 1px solid #cbd5e1;"


class ProcessButton(QPushButton):
    """A primary action starting work. Qt controls the disabled state."""
    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self.setStyleSheet(
            "QPushButton { " + GREEN_ACTION + " }"
            "QPushButton:hover { background: #166534; }"
            "QPushButton:pressed { background: #14532d; }"
            "QPushButton:focus { border-color: #f59e0b; }"
            "QPushButton:disabled { " + DISABLED_ACTION + " }"
        )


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


def compact_parameters(*pairs):
    """Two label/control pairs per row, without changing widgets or signals.

    Prefer short captions and complete tooltips. Long paths, status messages
    and action buttons remain outside this grid.
    """
    grid = QGridLayout()
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(6)
    grid.setVerticalSpacing(3)
    grid.setColumnStretch(1, 1)
    if len(pairs) > 1:
        grid.setColumnStretch(3, 1)
    for index, (caption, field) in enumerate(pairs):
        label = caption if isinstance(caption, QLabel) else QLabel(caption)
        label.setWordWrap(True)
        label.setBuddy(field)
        if field.toolTip() and not label.toolTip():
            label.setToolTip(field.toolTip())
        row, pair = divmod(index, 2)
        grid.addWidget(label, row, pair * 2)
        grid.addWidget(field, row, pair * 2 + 1)
    return grid


class CollapsibleSection(QWidget):
    """Disclosure only: never disables, rebuilds or resets the content."""
    def __init__(self, title, content, parent=None, *, expanded=True):
        super().__init__(parent)
        self.content = content
        self.toggle = QToolButton(self)
        self.toggle.setText(title)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setCheckable(True)
        self.toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.toggle.setToolTip('Свернуть или развернуть раздел. Параметры сохраняются.')
        self.toggle.setAccessibleName(title)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(self.toggle)
        layout.addWidget(content, 1)
        self.toggle.toggled.connect(self._set_expanded)
        self.toggle.setChecked(expanded)
        self._set_expanded(expanded)

    def _set_expanded(self, expanded):
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.content.setVisible(expanded)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred if expanded else QSizePolicy.Maximum)
        self.updateGeometry()


def compact_form_pair(form, first, second):
    """Combine two adjacent ordinary form rows; keep original labels/widgets."""
    row, role = form.getWidgetPosition(first)
    next_row, next_role = form.getWidgetPosition(second)
    if row < 0 or next_row != row + 1:
        return False
    labels = [form.labelForField(first), form.labelForField(second)]
    if not all(isinstance(label, QLabel) for label in labels):
        return False
    # Keep references to the removed layout items until the fields are
    # transferred. takeRow never deletes the existing widgets.
    removed = (form.takeRow(next_row), form.takeRow(row))
    form.insertRow(row, compact_parameters((labels[0], first), (labels[1], second)))
    return True
