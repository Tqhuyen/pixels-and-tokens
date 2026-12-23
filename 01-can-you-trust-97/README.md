# My AI scored 97%. Should I trust it?

Train a road-sign detector (RF-DETR Nano) on a free Kaggle T4, find near-duplicate photos shared by the training and test sets, and compare random splits with scene splits.

## Results

mAP@50 on the test set, 20 epochs, three runs per split type:

| Split | Runs | Average | Test photos with a near-duplicate in training |
|---|---|---|---|
| Random | 94.6, 96.4, 97.7 | 96.2 | 52% to 58% |
| Scene | 88.8, 92.4, 99.8 | 93.7 | 0% |

Traffic lights cause most of the spread: 62.7, 75.3 and 100 AP@50 in the scene splits. The run that scored 100 had only 10 traffic lights in its test set. Three runs on one 877-photo dataset show the problem; they do not give a universal number. Per-class numbers are in [`results.json`](results.json).

"Near-duplicate" means a DINOv2 ViT-S/14 cosine similarity of at least 0.85. A scene group also joins photos within five file numbers of each other with a similarity of at least 0.70.

## Run it on Kaggle

Create a notebook for each script, add the [Road Sign Detection](https://www.kaggle.com/datasets/andrewmvd/road-sign-detection) dataset (CC0) as input, turn internet on, and paste the script.

1. `1_train.py`: one T4. Trains once and writes `report.json`.
2. `2_find_duplicates.py`: CPU is enough. Writes `emb.npz` and `pairs.png`.
3. `3_random_vs_scene_split.py`: two T4s. Also add the output of step 2 as input. Save it as a script (`File > Editor type > Script`), because it starts one copy of itself per GPU.

RF-DETR Nano is licensed under Apache 2.0.
