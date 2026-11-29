"""Preprocessing policy shared by source viewers and numerical snapshots."""
from utils_new.images.processing import preprocess_image


def calculation_options(owner):
    controls = getattr(owner, 'hist_display_controls', None)
    return controls.calculation_options() if controls is not None else {}


def signature(owner):
    return tuple(sorted(calculation_options(owner).items()))


def calculation_image(owner, image):
    return preprocess_image(image, calculation_options(owner))


def preprocessing_changed(owner, redraw_original):
    key = signature(owner)
    if key != getattr(owner, '_calculation_preprocessing_signature', ()):
        owner._calculation_preprocessing_signature = key
        owner._preprocessed_frame = None
        jobs = getattr(owner, 'jobs', None)
        if jobs is not None:
            from ui.segmentation.controller import invalidate_prediction
            invalidate_prediction(owner, data_only=True)
            if hasattr(owner, 'current_cluster_labels'):
                owner.current_cluster_labels = None
        search = getattr(owner, 'auto_search', None)
        if search is not None and search.busy:
            search.cancel.set()
        sam = getattr(owner, 'sam_controller', None)
        if sam is not None:
            sam.invalidate()
            sam.frame = sam.identity()
            sam.host.frame_changed()
        check_model = getattr(owner, "check_settings_match_model", None)
        if check_model is not None:
            check_model()
        if jobs is not None:
            owner.display_current_image()
            return
    redraw_original()
