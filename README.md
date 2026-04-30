# Stereo Depth Project

PyTorch project for building a stereo depth estimation network from scratch.

## Goal

Input:

- Left RGB image: `[B, 3, H, W]`
- Right RGB image: `[B, 3, H, W]`

Output:

- Disparity map: `[B, 1, H, W]`
- Depth map: `[B, 1, H, W]`
- Confidence map: `[B, 1, H, W]`

## Planned Modules

- Shared CNN encoder
- Residual blocks
- Stereo cost volume
- Lightweight attention blocks
- Depth decoder
- Confidence head
- Training and evaluation loops

