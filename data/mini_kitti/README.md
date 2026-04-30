# Mini KITTI Sample

This folder contains a tiny public KITTI stereo sample pair for smoke tests.

It is not a training dataset. Use it to validate:

- image loading
- dataloader shape
- model forward pass
- visualization pipeline

## Structure

```text
training/
  image_2/
    000000_10.png  # left image
  image_3/
    000000_10.png  # right image
```

## Source

The sample pair was downloaded from the public MC-CNN repository:

- https://github.com/jzbontar/mc-cnn

