# Detection dataset

The images are not stored in git. They come from open Turkish licence plate
datasets on Roboflow Universe (CC BY 4.0), merged into a single `plate` class
and split into train / val / test.

Expected layout after download:

```
detection/data/
├── train/images  train/labels
├── val/images    val/labels
└── test/images   test/labels
```

The sources, image counts and the merge steps are listed here once the dataset is prepared.
