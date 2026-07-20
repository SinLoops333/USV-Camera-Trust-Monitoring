# Old workspace and bag inspection (Phase 3 restart)

**Date:** 2026-04-15  
**Inspector:** automated setup for `camera_phase3_restart`  
**Method:** read legacy scripts/nodes; `rosbag info --yaml` on each bag under `~/bags/usv/newbags_2021/`.

---

## 1. Directory layout (sibling benchmark target)

- **Legacy camera project root:**  
  `/home/sinloops/catkin_ws/src/4WD_description/src/camera/`
- **This benchmark root (new):**  
  `/home/sinloops/catkin_ws/src/4WD_description/src/camera/camera_phase3_restart/`
- **`camera_phase2/`:** exists but is effectively empty (only `__pycache__` observed); treat as non-source for code reuse.
- **Notable legacy subtrees:**
  - `nodes/camera_ai_overlay_node.py` — WaterSegNets LinkNet + optional YOLOv8 overlay; documents compressed image topic and default weights path.
  - `nodes/camera_ai_metrics_publisher_vec.py` — expects `/center_camera/image_color_ai` and `/center_camera/water_mask` when running full ROS pipeline (these are **processing outputs**, not raw bag topics).
  - `WaterSegNets/` — legacy segmentation repo + `trained_models/*.pth` checkpoints.
  - `experiments/check_bags_for_camera_data.sh`, `check_newbags_topics.sh` — bag topic validation against candidate image/mask topic lists.
  - `experiments/bag_suites.yaml` — lists `~/bags/usv/newbags_2021/*.bag` for evaluation suites.
  - `outputs/` — prior CSV/JSON run artifacts (reference only).

---

## 2. Bag corpus: `~/bags/usv/newbags_2021/`

| Bag file | Duration (s) | Indexed | Notes |
|----------|--------------|---------|-------|
| `dusk_barge.bag` | ~70 | yes | Center + left/right color **compressed**; IR raw; radar/imu/gnss present. |
| `dusk_mooring.bag` | ~50 | yes | Same camera pattern. |
| `dusk_party_glare.bag` | ~120 | yes | Longer; same pattern; useful for glare. |
| `move_pass_launch.bag` | ~81 | yes | Older start epoch; **no** `/center_camera/camera_info` in topic list (images still present). |
| `night_bridge.bag` | ~60 | yes | Night scene. |
| `night_tanker.bag` | ~140 | yes | Longest; night + dynamic vessel. |

**Relevance for Phase 3:** all six are **usable** for frame extraction: durations are tens of seconds to ~140 s, bags are indexed, and the center RGB stream is present. None were rejected as “too short” (that threshold is subjective; sub‑10 s would be suspicious — not the case here).

**Subfolder:** `_excluded_no_center_cam/` — excluded by naming convention; not used for the default benchmark list.

---

## 3. Image topics (facts from `rosbag info`)

### Center RGB (chosen for benchmark)

- **Topic:** `/center_camera/image_color/compressed`  
- **Type:** `sensor_msgs/CompressedImage`  
- **Presence:** present in all six bags above (message counts vary; on the order of hundreds per bag at ~12 Hz effective).

### Other imagers (not selected for shared benchmark)

- `/left_camera/image_color/compressed`, `/right_camera/image_color/compressed` — stereo color compressed.
- `/left_ir/rotated/image_raw`, `/right_ir/rotated/image_raw` — IR raw `sensor_msgs/Image`.

### Topics the old **on-robot** pipeline assumed (often **not** in raw bags)

Legacy `check_bags_for_camera_data.sh` searches for:

- Images: `/center_camera/image_color_ai`, `/center_camera/image_color`, `/center_camera/image_raw`, `/camera/image_raw`, `/camera/color/image_raw`
- Masks: `/center_camera/water_mask`, `/water_mask`, `/camera/water_mask`

**Finding:** for `newbags_2021`, the **reliable** center stream is **`/center_camera/image_color/compressed`**. The `*_ai` topic and water masks are produced **downstream** by nodes such as `camera_ai_overlay_node.py`, not guaranteed in the recording.

### Compressed vs raw

- Center and side color paths are **JPEG compressed** in these bags.
- IR paths are **raw** `sensor_msgs/Image`.

### Naming consistency across bags

- **Consistent:** `/center_camera/image_color/compressed` across all six.
- **Minor inconsistency:** `move_pass_launch.bag` omits some `camera_info` topics that exist in other bags; does not block decoding images.

---

## 4. Legacy segmentation / detection artifacts

- **WaterSeg default weights (overlay node):**  
  `.../camera/WaterSegNets/trained_models/model_Linknet_mobilenet_v2_DiceLoss_best_model40.pth`
- **Framework:** `segmentation_models_pytorch` LinkNet + MobileNetV2; checkpoint may require **compat shims** (see `camera_ai_overlay_node.py`: torchvision `ConvBNReLU` / `InvertedResidual`, SMP `linknet` module aliases).
- **Mask semantics:** overlay node sets `WATER_IS_INVERTED_MASK = True` (positive class treated as non-water; inverted for “water” visualization).

- **YOLO (legacy node):** expects local `.pt` under `nodes/yolo/` with `~yolo_model` default `yolov8n` — **the `yolo/` directory may be empty** on some checkouts; Ultralytics pretrained weights are used in Phase 3 tracks instead.

---

## 5. Implications for Phase 3 extraction

1. Decode `CompressedImage` with OpenCV `imdecode` → BGR PNGs on disk.
2. Store `bag_name`, `topic`, `ros_sec`, `ros_nsec`, `frame_index`, `path` in a manifest so every model sees identical inputs.
3. Do **not** assume masks or `image_color_ai` exist in bags.

---

## 6. Commands logged (inspection)

```bash
source /opt/ros/noetic/setup.bash
rosbag info --yaml ~/bags/usv/newbags_2021/dusk_barge.bag
# repeated for dusk_mooring, dusk_party_glare, move_pass_launch, night_bridge, night_tanker
```

Automated re-run: `python3 scripts/inspect_bags.py --config configs/extraction.yaml`
