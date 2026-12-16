# Third-party parts

The code in this repository (`counter/`, `eval/`, `tools/`, `configs/`, `tests/`, `web/js/seedeep.js`, `web/index.html`, `web/style.css`, `web/serve.py`, `fetch_assets.sh`) is under the MIT License (`LICENSE`).

These parts are not ours and keep their own licences:

| Part | Where it comes from | Licence | In this repository? |
|---|---|---|---|
| EfficientDet-Lite0 (float16), the object detection model | MediaPipe, Google LLC: `storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/` | Apache License 2.0 | No. `fetch_assets.sh` downloads it to `models/` and `web/models/`, unmodified, and checks its SHA-256. |
| MediaPipe Tasks Vision 0.10.21 (`vision_bundle.mjs`, `wasm/`) | Google LLC, npm package `@mediapipe/tasks-vision`, served by cdn.jsdelivr.net | Apache License 2.0 | No. `fetch_assets.sh` downloads it to `web/vendor/`, unmodified, and checks each file's SHA-256. |
| MediaPipe for Python (`mediapipe`), OpenCV (contrib build), NumPy, ReportLab | installed with `pip install -r counter/requirements.txt` | Apache 2.0 (MediaPipe, OpenCV), BSD (NumPy, ReportLab) | No. |
| Playwright (`playwright-core`), used only by `tests/web_check.mjs` | installed with `npm install playwright-core` | Apache License 2.0 | No. |
| `web/assets/sample_crosswalk_960.mp4` | a 24-second cut, scaled to 960 by 540, of DiagonalCrosswalkYongeDundas.webm by Raysonho, Wikimedia Commons | CC0 1.0 (public domain dedication) | Yes. |
| RF-DETR (`rfdetr`), the detector of `counter/tmc_detect_rfdetr.py`, and its model weights | Roboflow; installed with `pip install -r counter/requirements-tmc.txt`, and the package downloads the weights | Apache License 2.0 for the sizes the script offers (nano, small, medium, large); rfdetr's Atto, Femto, Pico, XL and 2XL models carry the PML 1.0 licence and are not offered | No. |
| `trackers`, `supervision`, PyTorch, OpenCV (`opencv-python`), NumPy and Pillow, with their own dependencies, used by the turning-movement count scripts; `openpyxl` if installed | installed with `pip install -r counter/requirements-tmc.txt` | Apache 2.0 (`trackers`, OpenCV), MIT (`supervision`, `openpyxl`), BSD-3-Clause with parts under other permissive licences (PyTorch, NumPy), MIT-CMU (Pillow); their dependencies keep their own licences | No. |
| NGSIM videos and vehicle trajectories, used to test the turning-movement counts (`TMC.md`) | U.S. Department of Transportation, Federal Highway Administration, through data.transportation.gov: datasets 8ect-6jqj (trajectories), mupt-aksf (Peachtree Street videos), uv3e-y54k (Lankershim Boulevard videos) | CC BY-SA 3.0 (trajectories), CC BY-SA 4.0 (videos) | No. The polygons in `configs/ngsim_*.json` were drawn by hand over frames of these videos; the zone numbers in `configs/zonemap_*.json` come from the NGSIM data analysis reports. |

The text of the Apache License 2.0 is in `third_party/APACHE-2.0.txt`.

The NGSIM datasets ask to be cited as follows (from each dataset's page; the access date is the reader's own):

- U.S. Department of Transportation Federal Highway Administration. (2016). Next Generation Simulation (NGSIM) Vehicle Trajectories and Supporting Data. [Dataset]. Provided by ITS DataHub through Data.transportation.gov. http://doi.org/10.21949/1504477
- U.S. Department of Transportation Federal Highway Administration. (2016). Next Generation Simulation (NGSIM) Program Peachtree Street Videos. [Dataset]. Provided by ITS DataHub through Data.transportation.gov. http://doi.org/10.21949/1504477
- U.S. Department of Transportation Federal Highway Administration. (2016). Next Generation Simulation (NGSIM) Program Lankershim Boulevard Videos. [Dataset]. Provided by ITS DataHub through Data.transportation.gov. http://doi.org/10.21949/1504477
