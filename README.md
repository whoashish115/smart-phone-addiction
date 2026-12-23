# Smartphone Addiction Prediction

Predicts how likely someone is to be addicted to their phone from their daily habits. My entry for
[Kaggle Playground Series S6E8](https://www.kaggle.com/competitions/playground-series-s6e8), scored on ROC AUC.

## Results

| | |
|---|---|
| Kaggle final rank | 1,592 of 3,531 teams |
| Private score | 0.96575 |
| Public score | 0.96597 |

## How it works

Three models are trained on 5 folds and blended.

| Model | Cross validation AUC | Share of the blend |
|---|---|---|
| LightGBM | 0.96383 | 20% |
| XGBoost | 0.96450 | 60% |
| CatBoost | 0.96334 | 20% |
| Blend | 0.96465 | |

On top of the given columns I added a few of my own, like screen time against work hours, sleep
deficit, notifications per app open, weekend against weekday use, and how many answers were missing.

## Run

Needs Python 3.14. Download `train.csv` and `test.csv` from the
[competition page](https://www.kaggle.com/competitions/playground-series-s6e8/data) into `data/`, then:

```bash
pip install -r requirements.txt
python train.py --smoke   # quick test on a small sample
python train.py           # full run, about 2.5 hours on 12 threads
```

The full run writes `submission.csv` and saves the 15 trained models in `models/`. Run it again and it
picks up whatever is already saved there. Delete `models/` to train from scratch.

The data and models are too big for the repo, so they are not included.

## Credits

Data by Yao Yan, Walter Reade and Elizabeth Park, CC BY 4.0.
