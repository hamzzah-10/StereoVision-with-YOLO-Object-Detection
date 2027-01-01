"""Test the repository's own depthEstimation.py on a KITTI raw recording.

This file contains no disparity or depth code. It executes depthEstimation.py
itself, so changes made there are tested here. Only rig-specific parts differ:
  * camera frames come from the KITTI image folders
  * calibration comes from KITTI, whose images are already rectified
  * baseline and scaling_factor are set for the KITTI cameras
  * the 640x480 resize is skipped because it would invalidate the calibration
"""
import ast
import builtins
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from project_paths import MODEL_DIR, REPO_ROOT

PIPELINE = Path(__file__).with_name('depthEstimation.py')
DATA_ROOT = REPO_ROOT.parent
DEFAULT_DRIVE = DATA_ROOT / 'kitti_drive_0005'
DEFAULT_CALIB = DATA_ROOT / 'kitti_calibration' / '2011_09_26' / 'calib_cam_to_cam.txt'

# Standard COCO names that are spelled differently in depthEstimation.py.
COCO_TO_REPO = {
    'airplane': 'aeroplane', 'motorcycle': 'motorbike', 'couch': 'sofa',
    'potted plant': 'pottedplant', 'dining table': 'diningtable', 'tv': 'tvmonitor',
}


def load_calibration(path, size):
    """Return the arrays depthEstimation.py loads, and the baseline in metres."""
    values = {}
    for line in path.read_text().splitlines():
        key, _, numbers = line.partition(':')
        if key in ('P_rect_02', 'P_rect_03'):
            values[key] = np.array(numbers.split(), dtype=float).reshape(3, 4)
    P1, P2 = values['P_rect_02'], values['P_rect_03']
    baseline = (P1[0, 3] - P2[0, 3]) / P1[0, 0]

    # Identity maps: KITTI images are already undistorted and rectified.
    width, height = size
    mapx, mapy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    arrays = {
        'mtxL': P1[:, :3], 'mtxR': P2[:, :3], 'distL': np.zeros((1, 5)), 'distR': np.zeros((1, 5)),
        'R1': np.eye(3), 'R2': np.eye(3), 'P1': P1, 'P2': P2, 'Q': np.eye(4),
        'map1x': mapx, 'map1y': mapy, 'map2x': mapx, 'map2y': mapy,
    }
    return arrays, baseline


def load_pipeline(constants):
    """Compile depthEstimation.py with the given top-level constants replaced."""
    tree = ast.parse(PIPELINE.read_text(encoding='utf-8'))
    remaining = dict(constants)
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in remaining:
                node.value = ast.copy_location(ast.Constant(remaining.pop(name)), node.value)
    if remaining:
        raise RuntimeError(f'{PIPELINE.name} no longer defines: {", ".join(remaining)}')
    return compile(tree, str(PIPELINE), 'exec')


class ImageFolderCamera:
    """Replacement for cv2.VideoCapture that reads image files."""

    def __init__(self, paths):
        self.paths = paths
        self.position = 0

    def isOpened(self):
        return True

    def read(self):
        if self.position >= len(self.paths):
            return False, None
        frame = cv2.imread(str(self.paths[self.position]))
        self.position += 1
        return frame is not None, frame

    def release(self):
        pass


def run_pipeline(left_paths, right_paths, calib, model_path, show=True, speak=False, on_frame=None):
    """Run depthEstimation.py over the image pairs.

    on_frame, if given, receives a dict of the images the script displayed.
    """
    import pyttsx3
    from ultralytics import YOLO

    first = cv2.imread(str(left_paths[0]))
    if first is None:
        raise ValueError(f'Could not read {left_paths[0]}')
    arrays, baseline = load_calibration(calib, first.shape[1::-1])
    code = load_pipeline({'baseline': float(baseline), 'scaling_factor': 1.0})
    cameras = {0: ImageFolderCamera(left_paths), 1: ImageFolderCamera(right_paths)}
    namespace = {'__name__': '__main__', '__file__': str(PIPELINE)}
    windows = {}

    def resize(image, size, *args, **kwargs):
        return image if size == (640, 480) else cv2.resize(image, size, *args, **kwargs)

    def imshow(title, image):
        windows[title] = image
        if show:
            cv2.imshow(title, image)

    def wait_key(delay=0):
        # The script calls this once per frame, after showing its windows.
        if on_frame:
            on_frame(dict(windows))
        key = cv2.waitKey(delay) if show else -1
        return ord('q') if cameras[0].position >= len(left_paths) else key

    def load_model(_):
        model = YOLO(str(model_path))

        def detect(image):
            # The script looks names up by position in its own list.
            names = namespace['names']
            results = []
            for result in model(image, verbose=False):
                boxes = []
                for box in result.boxes:
                    name = model.names[int(box.cls[0])]
                    boxes.append(SimpleNamespace(
                        conf=box.conf, xyxy=box.xyxy,
                        cls=[names.index(COCO_TO_REPO.get(name, name))]))
                results.append(SimpleNamespace(boxes=boxes))
            return results
        return detect

    silent = SimpleNamespace(say=lambda text: None, runAndWait=lambda: None)
    modules = {
        'cv2': SimpleNamespace(**{**vars(cv2), 'VideoCapture': cameras.__getitem__, 'resize': resize,
                                  'imshow': imshow, 'waitKey': wait_key,
                                  'destroyAllWindows': cv2.destroyAllWindows if show else lambda: None}),
        'numpy': SimpleNamespace(**{**vars(np), 'load': lambda path: arrays[Path(path).stem]}),
        'ultralytics': SimpleNamespace(YOLO=load_model),
        'pyttsx3': pyttsx3 if speak else SimpleNamespace(init=lambda: silent),
    }

    # Only depthEstimation.py sees the replacements; other libraries are unaffected.
    def import_module(name, *args, **kwargs):
        return modules[name] if name in modules else builtins.__import__(name, *args, **kwargs)

    namespace['__builtins__'] = {**vars(builtins), '__import__': import_module}
    exec(code, namespace)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--drive', type=Path, default=DEFAULT_DRIVE,
                        help='KITTI drive folder containing image_02 and image_03')
    parser.add_argument('--calib', type=Path, default=DEFAULT_CALIB)
    parser.add_argument('--model', type=Path,
                        help='YOLO checkpoint (default: models/ourBest.pt if present, else yolov8n.pt)')
    parser.add_argument('--save', type=Path, help='Write the displayed result to this .mp4 file')
    parser.add_argument('--no-display', action='store_true', help='Do not open windows')
    parser.add_argument('--speak', action='store_true', help='Enable the spoken summaries')
    parser.add_argument('--max-frames', type=int, help='Stop after this many frames')
    args = parser.parse_args()

    left_paths = sorted((args.drive / 'image_02' / 'data').glob('*.png'))[:args.max_frames]
    right_paths = [args.drive / 'image_03' / 'data' / path.name for path in left_paths]
    if not left_paths:
        parser.error(f'No images found in {args.drive / "image_02" / "data"}')
    missing = [path for path in right_paths if not path.is_file()]
    if missing:
        parser.error(f'Missing right image: {missing[0]}')
    if not args.calib.is_file():
        parser.error(f'Calibration file not found: {args.calib}')

    model_path = args.model
    if model_path is None:
        model_path = MODEL_DIR / 'ourBest.pt'
        if not model_path.is_file():
            MODEL_DIR.mkdir(exist_ok=True)
            model_path = MODEL_DIR / 'yolov8n.pt'
    print(f'Running {PIPELINE.name} on {len(left_paths)} KITTI frames with {model_path.name}')

    writer = None

    def save_frame(windows):
        nonlocal writer
        images = [image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                  for image in windows.values()]
        view = np.vstack(images)
        if writer is None:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*'mp4v'), 10, view.shape[1::-1])
            if not writer.isOpened():
                raise RuntimeError(f'Could not open {args.save} for writing')
        writer.write(view)

    run_pipeline(left_paths, right_paths, args.calib, model_path, show=not args.no_display,
                 speak=args.speak, on_frame=save_frame if args.save else None)
    if writer is not None:
        writer.release()
        print(f'Saved {args.save}')


if __name__ == '__main__':
    main()
