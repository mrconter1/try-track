# try-track

Computer vision experiments for building a map of a tiled floor from video: detect the grid lines and line crossings between tiles, recognise individual tiles, and stitch them into one global map.

## Status

Exploratory research code, not a finished tool. It is a collection of standalone scripts (viewers, annotators, training and inference) written while trying different approaches. The source videos are not in the repository (`*.mp4` is git-ignored), so most scripts need your own footage.

## Approaches in the code

- **Classic line and grid detection:** `line_detector.py`, `lsd_detector.py`, `contour_detector.py`, `auto_tile_detector.py` and the `grid_*` scripts find tile edges, fit a grid and unwarp the perspective. `pipeline_viewer.py` shows each step.
- **Tile signatures and map building:** `tile_signature_generator.py`, `build_global_map.py` and `incremental_map_builder.py` compute block hash signatures for each tile (in all four rotations in `build_global_map.py`) and place matching tiles in global coordinates. The idea is written out as pseudocode in [MAP_BUILDING_PIPELINE.md](MAP_BUILDING_PIPELINE.md).
- **Learned crossing detector:** annotate crossing points with `cross_annotator_gui.py` (or convert line annotations with `convert_lines_to_crossings.py`), generate training data and train a small PyTorch network with `data_gen_viewer.py` (for example `--train 10000 --epochs 50`), run it on video with `run_inference.py` or `crossing_viewer.py`, and export it with `export_model.py`. Exported ONNX versions are in the repo (`cross_net_*.onnx`).
- **Remote inference:** `server.py` is a FastAPI server with a `/predict` endpoint, and `cross_overlay_client.py` captures part of the screen and draws the server's detections as an overlay.
- **Tile matching network:** `tile_labeler.py` is a labelling GUI for tiles across frames and can train a tile embedding (`--train`, triplet loss) or a pairwise Siamese classifier (`--pairwise`) on `tile_labels.json`.

## Running

There is no requirements file. The scripts use Python 3 with `numpy`, `opencv-python`, `Pillow`, `matplotlib`, `scipy`, `torch` and `torchvision`; the GUIs use Tkinter or PyQt; the server needs `fastapi` and `uvicorn`; the overlay client needs `mss` and `requests`.

Examples:

```bash
python build_global_map.py --video path/to/video.mp4
python run_inference.py --input path/to/videos --model cross_detector_best.pth
python server.py --port 8000 --model path/to/checkpoint.pth
python cross_overlay_client.py --server http://localhost:8000
python tile_labeler.py --videos videos
```

The default branch is `test`.
