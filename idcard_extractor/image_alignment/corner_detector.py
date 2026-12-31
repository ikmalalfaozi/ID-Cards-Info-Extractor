import cv2
import numpy as np

from .image_transform import order_points  # noqa: F401  (tetap bisa diimpor dari sini untuk kompatibilitas)

_NON_INTERACTIVE_BACKENDS = {"agg", "pdf", "ps", "svg", "cairo", "template"}


def interactive_get_contour(corners, image):
    """
    Displays an interactive image, allowing the user to adjust the corners,
    and scales the obtained corners back to the original image size.
    """

    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from . import polygon_interactor as poly_i

    if matplotlib.get_backend().lower() in _NON_INTERACTIVE_BACKENDS:
        raise RuntimeError(
            f"interactive=True membutuhkan backend matplotlib interaktif (saat ini '{matplotlib.get_backend()}', "
            "mis. di Colab/Kaggle atau server tanpa layar). Pakai interactive=False atau jalankan secara lokal.")

    original_height, original_width = image.shape[:2]  # Store original image size

    # Determine maximum display size
    max_display_width = 800  # Adjust to your screen width
    max_display_height = 600  # Adjust to your screen height

    # Calculate scaling ratio
    width_ratio = max_display_width / original_width
    height_ratio = max_display_height / original_height
    scale_ratio = min(width_ratio, height_ratio)

    # Calculate display image size
    display_width = int(original_width * scale_ratio)
    display_height = int(original_height * scale_ratio)

    # Resize image for display
    display_image = cv2.resize(image, (display_width, display_height))

    # Scale initial corners
    display_corners = corners * scale_ratio

    poly = Polygon(display_corners, animated=True, fill=False, color="yellow", linewidth=1.0)
    fig, ax = plt.subplots()
    ax.add_patch(poly)
    ax.set_title(('Drag the corners of the box to the corners of the document. \n'
                  'Close the window when finished.'))
    p = poly_i.PolygonInteractor(ax, poly)
    ax.imshow(cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB))  # Convert BGR to RGB
    plt.show()

    new_display_points = p.get_poly_points()[:4]
    new_display_points = np.array([[p] for p in new_display_points], dtype="int32")
    new_display_points = new_display_points.reshape(4, 2)

    # Scale obtained corners back to original size
    new_points = new_display_points / scale_ratio
    new_points = np.array([[p] for p in new_points], dtype="int32")
    return new_points.reshape(4, 2)


_SELECT_BY = ("area", "mask_iou")


def _mask_iou(quad, mask):
    """IoU antara segiempat `quad` (4 titik) dan mask biner (nilai > 0), dihitung pada kotak pembatas keduanya."""
    quad = np.asarray(quad, dtype=np.float32)
    height, width = mask.shape[:2]
    x0, y0 = max(int(np.floor(quad[:, 0].min())) - 1, 0), max(int(np.floor(quad[:, 1].min())) - 1, 0)
    x1, y1 = min(int(np.ceil(quad[:, 0].max())) + 2, width), min(int(np.ceil(quad[:, 1].max())) + 2, height)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or x1 <= x0 or y1 <= y0:
        return 0.0
    x0, y0, x1, y1 = min(x0, xs.min()), min(y0, ys.min()), max(x1, xs.max() + 1), max(y1, ys.max() + 1)
    drawn = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(drawn, [np.round(quad - np.array([x0, y0], dtype=np.float32)).astype(np.int32)], 1)
    ref = mask[y0:y1, x0:x1] > 0
    union = np.logical_or(drawn.astype(bool), ref).sum()
    return float(np.logical_and(drawn.astype(bool), ref).sum()) / float(union) if union else 0.0


class CornerDetector:
    def __init__(self, model_type="heatmap", model_cfg=None, model_path=None, device=None, backend="onnx", select_by="area"):
        """
        Initialize the corner detector (DocAligner models, run directly with onnxruntime or, optionally, torch).

        Args:
            model_type (str): "heatmap" (default) or "point".
            model_cfg (str, optional): heatmap: 'fastvit_sa24' (default), 'fastvit_t8', 'lcnet100'; point: 'lcnet050'.
            model_path (str, optional): local ONNX file to use instead of the managed model.
            device (str, optional): "cpu", "cuda" or None for automatic (see idcard_extractor.config.get_device).
                With backend="onnx", CUDA is used only when onnxruntime-gpu is installed.
            backend (str): "onnx" (default, onnxruntime) or "torch" (onnx2torch, see requirements/torch-backend.txt;
                same corners, slower on CPU).
            select_by (str): how to choose between the DocAligner corners and the contour polygon when both have four
                points. "area" (default, the thesis setup): the larger area wins. "mask_iou": the quadrilateral that
                best matches the segmentation mask (highest IoU) wins; on the cleaned validation set this raised the
                IoU >= 0.90 rate from 95.5% to 97.3%. Needs a mask (otherwise there is no contour). Can be overridden per call.
        """
        from .corner_model import CornerModel

        self._check_select_by(select_by)
        self.select_by = select_by
        self.model = CornerModel(model_type=model_type, model_cfg=model_cfg, model_path=model_path, device=device,
                                 backend=backend)
        self.device = self.model.device

    @staticmethod
    def _check_select_by(select_by):
        if select_by not in _SELECT_BY:
            raise ValueError(f"select_by tidak dikenal: {select_by!r} (gunakan {', '.join(map(repr, _SELECT_BY))}).")

    def detect_corners(self, image, mask=None, interactive=False, select_by=None):
        """
        Detect the four corners of a document in the image.

        Args:
            image (numpy.ndarray): Input image (RGB).
            mask (numpy.ndarray, optional): Binary segmentation mask of the document (0 or 255).
            interactive (bool): Displays an interactive image, allowing the user to adjust the corners.
            select_by (str, optional): "area" or "mask_iou" for this call (None = the instance default, see __init__).

        Returns:
             Corners (numpy.ndarray): List of corner points [[x1, y1], [x2, y2], [x3, y3], [x4, y4]].
        """
        if select_by is None:
            select_by = self.select_by
        self._check_select_by(select_by)
        corners = self.model(image)
        if mask is not None:
            # Contour detection
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            detected_polygon = None
            detection_method = ""
            if contours:
                # 1. Try cv2.approxPolyDP first
                largest_contour = max(contours, key=cv2.contourArea)
                epsilon = 0.02 * cv2.arcLength(largest_contour, True)
                approx_polygon = cv2.approxPolyDP(largest_contour, epsilon, True)

                if len(approx_polygon) == 4:
                    detected_polygon = approx_polygon.reshape(-1, 2)
                    detection_method = "approxPolyDP"
                else:
                    # If not 4, try a slightly smaller/larger epsilon.
                    epsilon_alt1 = 0.01 * cv2.arcLength(largest_contour, True)
                    approx_polygon_alt1 = cv2.approxPolyDP(largest_contour, epsilon_alt1, True)

                    epsilon_alt2 = 0.03 * cv2.arcLength(largest_contour, True)
                    approx_polygon_alt2 = cv2.approxPolyDP(largest_contour, epsilon_alt2, True)

                    # Choose the one closest to the 4 corners (with priority 4)
                    potential_polygons = [approx_polygon, approx_polygon_alt1, approx_polygon_alt2]
                    best_candidate = None
                    min_diff = float('inf')

                    for poly in potential_polygons:
                        diff = abs(len(poly) - 4)
                        if diff < min_diff:
                            min_diff = diff
                            best_candidate = poly
                        elif diff == min_diff and len(poly) == 4:  # Prioritize 4 if there are multiple with the same diff
                            best_candidate = poly

                    if best_candidate is not None and len(best_candidate) == 4:
                        detected_polygon = best_candidate.reshape(-1, 2)
                        detection_method = "approxPolyDP"
                    else:
                        # 2. Fallback ke cv2.minAreaRect
                        rect = cv2.minAreaRect(largest_contour)
                        corners_float = cv2.boxPoints(rect)
                        detected_polygon = corners_float
                        detection_method = "minAreaRect"

                if len(corners) != 4 and len(detected_polygon) == 4:
                    corners = detected_polygon
                elif len(corners) == 4 and len(detected_polygon) == 4 and select_by == "mask_iou":
                    # the quadrilateral that matches the segmentation mask best wins (ties keep the DocAligner corners)
                    iou_contour = _mask_iou(order_points(detected_polygon.astype(np.float32)), mask)
                    iou_docaligner = _mask_iou(order_points(np.asarray(corners, dtype=np.float32)), mask)
                    if iou_contour > iou_docaligner:
                        corners = detected_polygon
                elif len(corners) == 4 and len(detected_polygon) == 4 and detection_method == "approxPolyDP":
                    area_docaligner = cv2.contourArea(corners.astype(np.float32))
                    area_contour = cv2.contourArea(detected_polygon.astype(np.float32))
                    if area_contour > area_docaligner:
                        corners = detected_polygon

        if len(corners) == 4:
            corners = order_points(corners)
        if interactive:
            corners = interactive_get_contour(np.array(corners), image)
            corners = corners.astype(np.float32)

        return corners
