# Model weight licensing

## Inventory

| Architecture | Unique weight files | Framework |
|---|---:|---|
| DenseNet161 | 29 | Torchvision |
| EfficientNetV2-S | 4 | Torchvision |
| ConvNeXt-Tiny | 3 | Torchvision |
| ResNet50 | 8 | Torchvision |
| Swin-Tiny | 3 | Torchvision |
| Faster R-CNN | 7 | Torchvision |
| YOLOv8 | 24 | Ultralytics |
| YOLO11 | 13 | Ultralytics |
| YOLO26 | 11 | Ultralytics |
| Total | 102 | |

## Distribution groups

| Package | Torchvision | Ultralytics | Total |
|---|---:|---:|---:|
| SYSTEM.zip | 21 | 6 | 27 |
| RESEARCH_EXTRA.zip | 33 | 42 | 75 |
| Total | 54 | 48 | 102 |

## Licensing considerations

The license of a software framework does not
automatically establish the license of every pretrained
or fine-tuned model weight.

The applicable conditions must be assessed using:

- Original pretrained weight provenance.
- Framework licensing.
- Training dataset conditions.
- Derived weight licensing.
- Rights holder authorization.

## Official reference locations

https://github.com/pytorch/vision/blob/main/LICENSE

https://docs.pytorch.org/vision/stable/models.html

https://www.ultralytics.com/license

## Status

All 102 unique weight files have been inventoried
and packaged locally.

Individual weight redistribution clearance has not
been established.

Historical pretrained weight binding remains incomplete.

The project's AGPL-3.0 software licensing policy does
not override third-party weight restrictions.
