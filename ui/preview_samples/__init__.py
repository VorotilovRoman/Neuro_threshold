"""Bundled photographs and hand-labelled examples, in original pixel coordinates."""
from dataclasses import dataclass
from pathlib import Path

from PyQt5.QtGui import QPixmap

from utils_new.annotations.geometry import convert_annotation
from utils_new.annotations.model import Annotation


@dataclass(frozen=True)
class Sample:
    filename: str
    label: str
    outline: tuple = ()

    def load(self):
        return QPixmap(str(Path(__file__).with_name(self.filename)))

    def annotation(self, kind, class_id=0):
        # Fit both boxes to the same annotated object as the segment.
        return convert_annotation(Annotation('segment', class_id, self.outline), kind, allow_lossy=True)


CHIP = Sample('chip.jpg', 'Чип', (
    (125, 209), (163, 58), (183, 63), (190, 34), (426, 90), (420, 120),
    (438, 125), (403, 276), (380, 270), (373, 298), (137, 243), (143, 214),
))
BOLT = Sample('bolt.jpg', 'Болт', (
    (79, 143), (85, 126), (130, 116), (140, 124), (148, 152), (459, 87),
    (467, 94), (479, 150), (475, 161), (167, 236), (170, 263), (165, 277),
    (118, 286), (105, 275), (91, 230),
))
FUSE = Sample('fuse.jpg', 'Предохранитель', (
    (188, 161), (198, 142), (197, 133), (255, 33), (418, 134), (359, 233),
    (352, 237), (341, 257), (328, 251), (291, 316), (282, 320), (240, 296),
    (279, 227), (239, 201), (200, 269), (158, 244), (159, 232), (195, 168),
))
LEAF = Sample('leaf.jpg', 'Лист', (
    (37, 175), (93, 171), (112, 144), (146, 112), (180, 90), (209, 75),
    (242, 63), (286, 53), (316, 51), (342, 52), (376, 60), (420, 79),
    (459, 103), (482, 125), (522, 170), (519, 178), (503, 190), (472, 227),
    (441, 253), (408, 275), (375, 289), (341, 299), (305, 304), (279, 303),
    (244, 297), (202, 284), (160, 263), (126, 238), (106, 216), (92, 185), (38, 190),
))
PLIERS = Sample('pliers.jpg', 'Клещи', ((37, 54), (533, 54), (533, 285), (37, 285)))
PEAR = Sample('pear.jpg', 'Груша', (
    (68, 189), (76, 131), (99, 85), (117, 69), (158, 45), (186, 38),
    (211, 38), (244, 46), (268, 59), (302, 86), (334, 109), (369, 128),
    (402, 148), (420, 163), (429, 179), (497, 168), (506, 165), (514, 179),
    (503, 188), (489, 185), (430, 194), (425, 210), (412, 222), (397, 234),
    (374, 244), (333, 251), (309, 260), (272, 282), (245, 297), (217, 305),
    (181, 307), (151, 301), (120, 287), (96, 263), (80, 236), (71, 211),
))
BGA = Sample('bga.jpg', 'Пустота в шарике BGA')
