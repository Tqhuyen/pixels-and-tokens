# Count cars in video: 595 vs 593 by hand

Detect vehicles with a pretrained RF-DETR, track them with ByteTrack, count line crossings, and check every count against a hand count of the same video. No training.

## Results

Vehicles moving left in 18.7 minutes of drone video. By hand: 593.

| Method (RF-DETR Medium) | Count |
|---|---|
| Track numbers, all directions | 2,010 |
| Line | 790 |
| Line + zone | 595 |

| Frames used | Plain overlap | Distance IoU |
|---|---|---|
| Every frame | 595 | |
| Every 3rd | 586 | 586 |
| Every 5th | 209 | 583 |
| Every 6th | 66 | 576 |
| Every 10th | 9 | 418 |

RF-DETR Nano counted 591 with every frame and took 7.7 minutes on a Kaggle T4. Medium took 18.

A total can hide errors, so `2_count.py` also pairs each crossing with the hand count (within 15 frames) and reports `missed` and `extra` in [`results.json`](results.json). With every frame it reports 5 missed and 7 extra. Checked by eye, three of each are the same three cars, logged at the wrong time in the hand count. The rest are 3 trailers and 1 double box (extra), and 1 hidden car and 1 jump in the footage (missed).

This is one daytime video from one angle. The distance IoU threshold of -0.5 was tested on this video only.

## Run it

1. Download `20200728_Mavic_Air_Cropped.mp4` and `groundTruth.csv` from [DroneTrafficZA2020](https://doi.org/10.17632/wdfkxsnpzc.1) (Broekman, Gräbe and Steyn, CC BY 4.0).
2. Rename the video to `traffic.mp4`, add it to a Kaggle notebook as a dataset, turn on internet and one T4, and run `1_detect.py`.
3. Put `detections_medium.npz`, `detections_nano.npz` and `groundTruth.csv` next to `2_count.py` and run it. A CPU is enough.

RF-DETR Nano and Medium and the trackers library are licensed under Apache 2.0.
