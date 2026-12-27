# Air time

Predicts where NFL players run while a pass is in the air, and replays each play with the prediction drawn over what happened. Built for the [Big Data Bowl 2026 prediction task](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction).

**[Try the demo](https://sharadrpatel.github.io/nfl-movement/)**: move the ball and watch where the model thinks everyone will run. It runs entirely in your browser.

Results on 2,050 real plays from the last 41 games in the dataset (24 December 2023 to 7 January 2024), none of them used for training or tuning:

| Method | RMSE (yards) |
|---|---:|
| Stand still | 4.194 |
| Constant velocity | 1.599 |
| Receiver meets ball | 1.533 |
| **Model** | **0.542** |

Resampling whole games gives a 95% range of 0.50 to 0.59 for the model. As in the competition, it's told where the ball will land and how long the pass stays in the air. These are not leaderboard scores, which come from other games.

Longer passes are harder:

| Time in the air | Test plays | Model RMSE (yards) |
|---|---:|---:|
| Up to 1 second | 1,168 | 0.16 |
| 1.1 to 2 seconds | 722 | 0.45 |
| 2.1 to 3 seconds | 152 | 0.93 |
| Over 3 seconds | 8 | 1.57 |

## Run it

```sh
pip install -r requirements.txt
python -m airtime.synth        # write simulated plays in the NFL file format
python -m airtime.train        # train, then compare with the baselines
python -m airtime.export       # save sample plays for the viewer
python -m http.server -d viewer
```

Then open http://localhost:8000. Run the tests with `pytest`. Scores from simulated plays only show that the code works.

## Get the real data

1. Sign in to Kaggle, open the competition page and accept its rules.
2. Create an API token in your Kaggle account settings.
3. Run:

```sh
kaggle competitions download -c nfl-big-data-bowl-2026-prediction -p data/raw
unzip data/raw/*.zip -d data/raw
python -m airtime.train --data data/raw/train --out runs/real --epochs 60 --batch 64 --lr 3e-3
python -m airtime.export --data data/raw/train --run runs/real
```

These are the settings behind the table above. If a column is missing, the loader stops and names it.

The competition rules don't allow sharing the data, so `data/` and `viewer/plays.json` are ignored by git. Don't publish a viewer that contains real plays. The scores are in [results/metrics.json](results/metrics.json).

## Use the trained model

`model/air-time.pt` holds the trained weights (209,186 numbers, no tracking data). To score it on the real data, copy it to `runs/real/model.pt` and run `python -m airtime.train --data data/raw/train --out runs/real --test-only`.

`python -m airtime.demo` rebuilds the demo page in `docs/`. The page runs the same network in plain JavaScript, and a test checks that it matches PyTorch to within 0.02 yards. Its starting positions are simulated.

The training data is licensed CC BY-NC 4.0, so use the model for non-commercial purposes only. Data: NFL Big Data Bowl 2026, National Football League and Kaggle.

## How it works

1. `data.py` flips every play to run left to right and collects each player's last second of motion.
2. A GRU summarizes each player's motion, and attention lets players react to each other.
3. The model predicts a *correction* to constant velocity, so before training it already equals that baseline.

## Decisions worth knowing

- **Games are split by date**: train on the earliest, tune on later ones, test once on the latest. I compared three training settings on the validation games, and only the best one was scored on the test games. A random split would leak, because plays from one game share players and tactics.
- **Baselines need no training.** "Receiver meets ball" sends the receiver to the landing spot and moves everyone else at constant velocity. It misses receivers by 0.71 yards on average and defenders by 1.50. The model misses by 0.28 and 0.44.
- **The demo doesn't show a score.** Its players are simulated, so there is no true answer. On simulated plays the model does no better than constant velocity (1.15 against 1.18 yards), because it learned how real players move.
- **The viewer shows an even spread** from the model's best play to its worst.
- **A test proves the model can't see the future.** It scrambles the true paths and checks that predictions don't change.

## Next steps

- Find where the model fails by coverage and route.
- Add player features such as height, weight and position.
