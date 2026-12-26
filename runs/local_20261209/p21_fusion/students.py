"""Fit alternative input stems on Train2000 images, retaining E6's task-specific detector."""
from pathlib import Path
import json, sys, time, ctypes
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import numpy as np
import cv2
import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.nn.modules import Conv

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
sys.path[:0]=[str(WORK/'p16_high_iou'), str(WORK/'p10_model_ablation'),str(WORK/'p20_native_tiles')]
from capture_proposals import CHECKPOINT, source_paths
from prepare_boxes import image_array, labels_for
