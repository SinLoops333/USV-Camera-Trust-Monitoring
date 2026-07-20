# Track 1 — Legacy WaterSeg (LinkNet + MobileNetV2)

## Source

- Code reference: `~/catkin_ws/src/4WD_description/src/camera/nodes/camera_ai_overlay_node.py`
- Weights (read-only): `.../camera/WaterSegNets/trained_models/model_Linknet_mobilenet_v2_DiceLoss_best_model40.pth`

## Dependencies

- Python 3.8+
- `torch`, `opencv-python`, `numpy`
- `segmentation-models-pytorch==0.3.3` (version sensitive)
- `torchvision` compatible with your torch build

## Ubuntu 20.04 / PyTorch 2.x notes

The checkpoint is a **pickled `nn.Module`**, not a weights-only tensor bundle. On PyTorch 2.4+, `torch.load(..., weights_only=True)` **rejects** this file. You must use the same sequence as `camera_ai_overlay_node.py`:

1. Try `weights_only=True` (fails for this checkpoint).
2. Install **torchvision** MobileNet shims (`ConvBNReLU`, `InvertedResidual`).
3. Install **SMP** `linknet` module aliases **before** unpickling.
4. `torch.load(..., weights_only=False)` from a **trusted** checkpoint.

If shims are applied **after** unpickle begins, you get `ModuleNotFoundError: segmentation_models_pytorch.linknet`.

## Install (example)

```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip3 install segmentation-models-pytorch==0.3.3 opencv-python-headless pyyaml
```

## Run

```bash
source /opt/ros/noetic/setup.bash   # only if you use sibling scripts needing ROS
python3 infer.py --config ../../configs/benchmark.yaml
```

## Outputs

- `outputs/legacy_waterseg/metrics.json`
- `outputs/legacy_waterseg/overlays/*.png` — cyan overlay where model predicts water (after inversion consistent with legacy node).

## Known limitations

- Trained for **water vs non-water**, not ADE/COCO semantics.
- 256×256 inference — fine for relative benchmarking, not full-res metric claims.
