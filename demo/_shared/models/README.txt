Models used by the live demos, in ONNX format for ONNX Runtime Web

The Ultralytics YOLO models are licensed under the GNU Affero General Public License v3.0
(AGPL-3.0, https://www.ultralytics.com/license); the full text is in LICENSE-AGPL-3.0.txt next to this file.
The RF-DETR, Fast Plate OCR and Garbage Classification CNN models at the end of this list have their own licenses,
given with each.

Files ending in .onnxq hold an fp32 ONNX graph whose large weights are stored as IEEE half floats, to halve the
download. The page widens the weights back to fp32 before the model runs, so the graph that runs is the original
fp32 one; on test frames the detections and scores matched the fp32 model.

- yolo26n.onnx: Ultralytics YOLO26n, trained by Ultralytics on the COCO dataset (80 classes). Exported with
  Ultralytics 8.4.228 at 640 x 640, end-to-end output (no separate NMS step). Used by the Vehicle Speed Estimation,
  Safety Lane Violation Detection, Vehicle Distance Measurement and Traffic Signs Recognition demos in place of the
  larger YOLOv8x, YOLO12x and YOLO11l models of those projects, so that it runs in a browser.

- yolov8n-pose.onnx: Ultralytics YOLOv8n-pose, trained by Ultralytics on COCO keypoints (17 body points).
  Exported at 640 x 640. Used by the Pose Detection demo; the project runs the same YOLOv8 pose family in
  Wolfram Mathematica.

- vehicle-plate.onnxq: the YOLO12m plate detector of the Vehicle Distance Measurement project (vehicle-plate.pt,
  one class, vehicle-plate), trained by Kemal Kılıçaslan. Exported at 320 x 320 for vehicle crops. Used by the
  Vehicle Distance Measurement demo to blur plates; it is downloaded only when plate blurring is turned on.

- traffic-signs-recognition-yolo11n-seg.onnx: Ultralytics YOLO11n-seg trained by Kemal Kılıçaslan on the Ultralytics
  Platform on 48 traffic signs (traffic-signs-recognition-yolo11n-seg.pt). Used by the Traffic Signs Recognition demo
  in place of the project's YOLO11l (Traffic-Signs-Recognition.pt, 24 signs), so that the demo also runs on phones;
  the demo uses its boxes only. Exported at 640 x 640; box mAP50 72.0% on the validation images.

- vehicle-plates-in-detection-yolo11n-seg.onnx: Ultralytics YOLO11n-seg plate model (one class, vehicle-plate), trained by
  Kemal Kılıçaslan on the Ultralytics Platform (vehicle-plates-in-detection-yolo11n-seg.pt). Used by the Traffic Signs
  Recognition demo in place of the project's YOLO11l plate model (Vehicle-Plates-in-Turkey.pt), boxes only. Exported
  at 320 x 320: it runs on vehicle crops. Box mAP50 90.9% on the validation images.

- himym-actor-detection-yolov8n-seg.onnx: Ultralytics YOLOv8n-seg trained by Kemal Kılıçaslan on the Ultralytics
  Platform on three characters of How I Met Your Mother (himym-actor-detection-yolov8n-seg.pt: Barney-Stinson,
  Robin-Scherbatsky, Ted-Mosby). Used by the Face Detection and Person Recognition demo in place of the project's
  YOLOv8m (How-I-Met-Your-Mother-Person-Recognition-model.pt), boxes only. Exported at 640 x 640; box mAP50 97.2% on
  the validation images.

- industrial-safety-gear-detection-yolo26n.onnx: Ultralytics YOLO26n trained by Kemal Kılıçaslan with the settings of
  the Industrial Safety Gear Detection project's YOLO26x (industrial-safety-gear-detection-yolo26n.pt, five classes:
  person, helmet, safety-vest, gloves, face-mask) at 1280 x 1280; mAP50 98.3% on the validation images (97.1% for the
  YOLO26x). Used by the demo in place of the YOLO26x, whose memory use closed the page in Safari on iPhone. Exported
  with a free input size, so that the demo can run it at 1280 (as the project does), 960 or 640.

- road-surface-obstacle-and-traffic-warning-object-segmentation-yolo26n-seg.onnx: Ultralytics YOLO26n-seg trained by
  Kemal Kılıçaslan with the settings of the Road Surface Obstacle and Traffic Warning Object Segmentation project's
  YOLO26x-seg (five classes: pothole, traffic-cone, road-barrier, patch, crack) at 1280 x 1280; mask mAP50 96.7% on the
  validation images (96.9% for the YOLO26x-seg). Used by the demo in place of the YOLO26x-seg, for phones. Exported with
  a free input size; outputs the boxes with 32 mask coefficients each, and the mask prototypes.

- visdrone-yolo26n.onnx: Ultralytics YOLO26n trained by Kemal Kılıçaslan on the VisDrone-DET dataset with the settings of
  the projects' YOLO26x (visdrone.pt; ten classes: pedestrian, people, bicycle, car, van, truck, tricycle,
  awning-tricycle, bus, motor) at 1280 x 1280; mAP50 50.3% on the validation images (60.4% for the YOLO26x). Used by
  the Vehicle and Pedestrian Traffic Analysis and the Parking Lot Occupancy and Vehicle Trajectory Prediction demos in
  place of the YOLO26x, for phones. Exported with a free input size. Outputs the raw boxes and class scores, without an
  NMS step, so that each demo decodes them as its project does: OpenCV's NMSBoxes per class on a 1280 x 1280 square
  for the traffic project, Ultralytics' non_max_suppression() on the rectangular input of predict() (1280 x 736 for a
  16:9 video) for the parking project.

- fer-2013-yolo26n-cls.onnx: the YOLO26n-cls classification model of the Facial Expression Recognition demo
  (fer-2013-yolo26n-cls.pt, seven FER-2013 classes: angry, disgust, fear, happy, neutral, sad, surprise), Ultralytics
  YOLO26n-cls trained by Kemal Kılıçaslan on the FER-2013 images at 224 x 224. The project's notebook trains a VGG19
  model whose weights were not kept; the demo runs this model in its place. Exported with Ultralytics 8.4.228 at
  224 x 224, full precision; outputs the seven class probabilities. On the 7,178 test images of the project, it
  classifies 70.2% right, as the .pt file does (66.3% for the notebook's VGG19). It replaced a YOLO26x-cls model
  (71.8%) whose memory use closed the page in Safari on iPhone.

- vehicle-plates-rfdetr.onnxq: the RF-DETR Large plate detector of the Vehicle Plates Detection and Reading project
  (checkpoint_best_total.pth, class 1: vehicle-plate), trained by Kemal Kılıçaslan with RF-DETR, which is licensed
  under the Apache License 2.0 (https://github.com/roboflow/rf-detr; full text in LICENSE-Apache-2.0.txt).
  Exported with rfdetr 1.13.1 at 704 x 704; outputs dets (boxes) and labels (class logits).

- plate-ocr-cct-s-v2.onnx: cct-s-v2-global-model of Fast Plate OCR by ankandrew
  (https://github.com/ankandrew/fast-plate-ocr), MIT License (full text in LICENSE-fast-plate-ocr-MIT.txt).
  Unchanged copy of cct_s_v2_global.onnx: RGB 64 x 128 input, ten character slots over 0-9, A-Z and "_".
  Used by the Vehicle Plates Detection and Reading demo, as in the project.

- garbage-cnn.onnx: the CNN of the Garbage Classification with Convolutional Neural Network (CNN) project
  (mymodel.keras, the notebook's checkpoint of epoch 49; six TrashNet classes: cardboard, glass, metal, paper, plastic, trash), trained by Kemal Kılıçaslan
  with the project's notebook. Converted to ONNX from the weights in the .keras file, without running its code:
  224 x 224 x 3 RGB input scaled to 0-1, as the notebook gives it; outputs the six class probabilities. Full
  precision. On the 251 validation images of the notebook's split, it gives the same probabilities as Keras (largest
  difference 4e-7) and classifies 154 right (61.4%).
  Not an Ultralytics model: it is licensed with its project under CC BY-NC-ND 4.0
  (https://creativecommons.org/licenses/by-nc-nd/4.0/).

Source code of the projects: https://github.com/kemalkilicaslan
