# Resources: Detection Segmentation and Pose

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Zhang, Lipton, Li and Smola, *Dive into Deep Learning* ([free online](https://d2l.ai/chapter_computer-vision/bounding-box.html)) | [20.3](https://d2l.ai/chapter_computer-vision/bounding-box.html) boxes, [20.4](https://d2l.ai/chapter_computer-vision/anchor.html) anchors, IoU and NMS, [20.5](https://d2l.ai/chapter_computer-vision/multiscale-object-detection.html) multiscale detection, [20.7](https://d2l.ai/chapter_computer-vision/ssd.html) SSD, [20.8](https://d2l.ai/chapter_computer-vision/rcnn.html) R-CNN family, [20.9](https://d2l.ai/chapter_computer-vision/semantic-segmentation-and-dataset.html) and [20.11](https://d2l.ai/chapter_computer-vision/fcn.html) segmentation | Detection and segmentation with code |
| Prince, *Understanding Deep Learning* ([free from the author](https://udlbook.github.io/udlbook/)) | The chapter on convolutional networks, its applications section | Detection and segmentation in context |
| Stanford CS231n course notes ([free online](https://cs231n.github.io/)) | The modules on convolutional networks | Background for backbones and heads |

## Papers

Boxes and detectors:

- Girshick, Donahue, Darrell and Malik, [*Rich feature hierarchies for accurate object detection and semantic segmentation*](https://arxiv.org/abs/1311.2524) (R-CNN).
- Girshick, [*Fast R-CNN*](https://arxiv.org/abs/1504.08083).
- Ren, He, Girshick and Sun, [*Faster R-CNN*](https://arxiv.org/abs/1506.01497). Our summary is in [paper.md](paper.md).
- Redmon, Divvala, Girshick and Farhadi, [*You only look once*](https://arxiv.org/abs/1506.02640) (YOLO).
- Liu and coauthors, [*SSD: single shot multibox detector*](https://arxiv.org/abs/1512.02325).
- Lin, Goyal, Girshick, He and Dollár, [*Focal loss for dense object detection*](https://arxiv.org/abs/1708.02002) (RetinaNet).
- Lin and coauthors, [*Feature pyramid networks for object detection*](https://arxiv.org/abs/1612.03144).
- Tian, Shen, Chen and He, [*FCOS: fully convolutional one-stage object detection*](https://arxiv.org/abs/1904.01355).
- Zhou, Wang and Krähenbühl, [*Objects as points*](https://arxiv.org/abs/1904.07850) (CenterNet).
- Carion and coauthors, [*End-to-end object detection with transformers*](https://arxiv.org/abs/2005.12872) (DETR).

Losses and post-processing:

- Rezatofighi and coauthors, [*Generalized intersection over union*](https://arxiv.org/abs/1902.09630).
- Zheng and coauthors, [*Distance-IoU loss*](https://arxiv.org/abs/1911.08287), which also defines CIoU.
- Bodla, Singh, Chellappa and Davis, [*Soft-NMS: improving object detection with one line of code*](https://arxiv.org/abs/1704.04503).

Segmentation:

- Long, Shelhamer and Darrell, [*Fully convolutional networks for semantic segmentation*](https://arxiv.org/abs/1411.4038).
- Ronneberger, Fischer and Brox, [*U-Net*](https://arxiv.org/abs/1505.04597).
- Milletari, Navab and Ahmadi, [*V-Net*](https://arxiv.org/abs/1606.04797): an early use of a Dice loss.
- He, Gkioxari, Dollár and Girshick, [*Mask R-CNN*](https://arxiv.org/abs/1703.06870).
- Kirillov and coauthors, [*Panoptic segmentation*](https://arxiv.org/abs/1801.00868).

Keypoints and pose:

- Newell, Yang and Deng, [*Stacked hourglass networks for human pose estimation*](https://arxiv.org/abs/1603.06937).
- Cao, Simon, Wei and Sheikh, [*Realtime multi-person 2D pose estimation using part affinity fields*](https://arxiv.org/abs/1611.08050) (OpenPose).
- Xiao, Wu and Wei, [*Simple baselines for human pose estimation and tracking*](https://arxiv.org/abs/1804.06208).
- Zhang and coauthors, [*Distribution-aware coordinate representation for human pose estimation*](https://arxiv.org/abs/1910.06278): better heatmap decoding.

## Evaluation rules

- [COCO detection evaluation](https://cocodataset.org/#detection-eval) and [keypoint evaluation](https://cocodataset.org/#keypoints-eval), with the [evaluation code](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py). Lin and coauthors describe the dataset in [*Microsoft COCO*](https://arxiv.org/abs/1405.0312).
- [Pascal VOC development kit document](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/devkit_doc.pdf): matching rule and both AP definitions.

## Look up

- torchvision: [operators overview](https://docs.pytorch.org/vision/stable/ops.html), [`box_iou`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.box_iou.html), [`box_convert`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.box_convert.html), [`nms`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.nms.html), [`batched_nms`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.batched_nms.html), [`roi_align`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.roi_align.html), [`roi_pool`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.roi_pool.html), [`sigmoid_focal_loss`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.sigmoid_focal_loss.html), [`generalized_box_iou_loss`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.generalized_box_iou_loss.html) and the [pretrained detection models](https://docs.pytorch.org/vision/stable/models.html).
- SciPy: [`ndimage.label`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html) for connected components.

## Where this topic is used later

- [Vision transformers and multimodal](../vision-transformers-and-multimodal/README.md)
- [Generative models](../generative-models/README.md)
