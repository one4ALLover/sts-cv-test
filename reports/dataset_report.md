# Dataset report

## Dataset preparation

- All 40 original images were manually reviewed.
- Missing and incorrect annotations were corrected using CVAT.
- Corrected annotations passed automated validation.
- Original dataset was preserved.
- Related images were grouped before splitting.
- Random seed: 42
- Split score: 102.0

## Dataset split

| Split | Images | Objects |
|---|---:|---:|
| train | 28 | 555 |

## Original dataset issues

- Missing annotation files: 10.
- Invalid bounding boxes: 4.
- Unknown class ID occurrences: 2.
- Corrupted images: 0.

## Splitting methodology

Related frames were grouped to reduce the risk of data leakage.
Groups were assigned to train, validation and test subsets.
The algorithm evaluated up to 1000 candidate splits.
Class coverage and target proportions of 70/15/15 were used as selection criteria.

## Limitations

- The dataset contains only 40 images.
- Class distribution is imbalanced.
- The lorry class is absent from the test subset.
- The distinction between truck and lorry is not explicitly defined in the provided class list.
- Evaluation metrics may be unstable due to the small dataset size.
- The dataset is intended for demonstrating the experimental pipeline.
| val | 7 | 166 |

## Original dataset issues

- Missing annotation files: 10.
- Invalid bounding boxes: 4.
- Unknown class ID occurrences: 2.
- Corrupted images: 0.

## Splitting methodology

Related frames were grouped to reduce the risk of data leakage.
Groups were assigned to train, validation and test subsets.
The algorithm evaluated up to 1000 candidate splits.
Class coverage and target proportions of 70/15/15 were used as selection criteria.

## Limitations

- The dataset contains only 40 images.
- Class distribution is imbalanced.
- The lorry class is absent from the test subset.
- The distinction between truck and lorry is not explicitly defined in the provided class list.
- Evaluation metrics may be unstable due to the small dataset size.
- The dataset is intended for demonstrating the experimental pipeline.
| test | 5 | 145 |

## Original dataset issues

- Missing annotation files: 10.
- Invalid bounding boxes: 4.
- Unknown class ID occurrences: 2.
- Corrupted images: 0.

## Splitting methodology

Related frames were grouped to reduce the risk of data leakage.
Groups were assigned to train, validation and test subsets.
The algorithm evaluated up to 1000 candidate splits.
Class coverage and target proportions of 70/15/15 were used as selection criteria.

## Limitations

- The dataset contains only 40 images.
- Class distribution is imbalanced.
- The lorry class is absent from the test subset.
- The distinction between truck and lorry is not explicitly defined in the provided class list.
- Evaluation metrics may be unstable due to the small dataset size.
- The dataset is intended for demonstrating the experimental pipeline.
| bicycle | 3 | 1 | 1 |
| car | 330 | 96 | 100 |
| motorcycle | 10 | 1 | 1 |
| bus | 9 | 8 | 1 |
| truck | 19 | 6 | 4 |
| lorry | 4 | 1 | 0 |
| trailer | 7 | 1 | 2 |
| police | 8 | 3 | 1 |
| ambulance | 6 | 2 | 2 |
| fire_truck | 4 | 2 | 1 |
| pedestrian | 155 | 45 | 32 |
