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

## Files

| | |
|---|---|
| `notebook.ipynb` | charts of the data, scores and what the model uses |
| `train.py` | features, training and blending |
| `models/` | the 15 trained models |
| `kaggle/` | the two entries I submitted |

`kaggle/submission.csv` is the one scored above. `submission_v2.csv` was a later experiment and its
code isn't here.

## Run

Needs Python 3.14. Download `train.csv` and `test.csv` from the
[competition page](https://www.kaggle.com/competitions/playground-series-s6e8/data) into `data/`, then:

```bash
pip install -r requirements.txt
python train.py           # uses the saved models, about 5 minutes
python train.py --smoke   # trains on a small sample as a quick test
```

To train from scratch, delete `models/` first. That takes about 2.5 hours on 12 threads.

The saved models are from a retrain, so the `submission.csv` you get is very slightly different from
the one I submitted.

## Credits

Data by Yao Yan, Walter Reade and Elizabeth Park, CC BY 4.0.
