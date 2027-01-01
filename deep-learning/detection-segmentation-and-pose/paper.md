# Paper: Faster R-CNN, Towards Real-Time Object Detection with Region Proposal Networks

Shaoqing Ren, Kaiming He, Ross Girshick and Jian Sun. A conference version appeared in 2015 and a longer journal version followed. [arXiv:1506.01497](https://arxiv.org/abs/1506.01497). This note follows the longer version. Back to the [topic](README.md).

## The problem

The strong detectors of the time worked in two steps. An outside method proposed a couple of thousand regions per image, and a CNN classified each one. Fast R-CNN had made the second step much cheaper by running the convolutions once per image and cutting each region's features out of the shared map.

That left the first step as the slow one. The most popular proposal method, Selective Search, groups pixels using hand-designed cues, and the paper puts its cost at about 2 seconds per image on a CPU. It also learns nothing from the detection data.

## The idea

Make the network propose the regions itself. A **region proposal network** (RPN) is a small stack of convolutions that reads the same feature map as the detector. It slides over every position and, at each one, outputs two things: a score for "object or not" and a correction to a box.

The corrections are measured from **anchors**, fixed reference boxes centred at each position. The paper uses 3 sizes and 3 aspect ratios, so 9 anchors per position, each with its own output weights. This is how one feature map computed at one image scale can report both small and large, tall and wide objects. Earlier methods resized the image several times or used filters of several shapes.

An anchor is a positive training example if it overlaps a true box with IoU above 0.7, or if it is the best match for some true box. It is negative if its IoU with every true box is below 0.3, and ignored otherwise. The box target is relative to the anchor: the shift of the centre divided by the anchor's size, and the logarithm of the width and height ratios. The loss adds a classification term and a smooth L1 box term that counts only for positive anchors, which is the pattern our grid detector uses.

The proposals overlap heavily, so NMS at IoU 0.7 thins them, and the best few hundred go to a Fast R-CNN head. The two parts share their convolutions. The authors train them in four alternating steps, and also describe a joint training that treats the proposals as fixed in the backward pass.

## What they showed

The tests use the Pascal VOC and MS COCO datasets.

- On VOC 2007 with the VGG-16 backbone, 300 proposals from the RPN gave a mAP of 69.9%, against 66.9% for the same detector with 2000 Selective Search proposals.
- The whole system ran at about 5 images per second on a GPU of that time, with the proposal step adding about 10 milliseconds. Selective Search plus Fast R-CNN ran at about 0.5.
- Removing the box correction at test time, so that raw anchors served as proposals, dropped the mAP considerably. The anchors alone are too coarse.
- One anchor per position was worse than several. Three sizes with a single shape did almost as well as all nine on VOC.
- A one-stage variant, which classified dense sliding windows directly, scored about 5 points lower than the two-stage system in their comparison.

## What changed since

Anchors and the shared proposal network spread quickly, and Mask R-CNN added a mask head to this design. Feature pyramids were later added to handle scale better, and RoI align replaced the rounding in the pooling step. One-stage detectors closed much of the accuracy gap, helped by focal loss. Later anchor-free designs removed the reference boxes, and DETR removed both anchors and NMS.

The speeds and scores above belong to the backbones and hardware of 2015. The idea that has lasted is that proposals can be learned from the same features that classify them.
