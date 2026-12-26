# Air time

Predicts where NFL players run while a pass is in the air, and replays each play with the prediction drawn over what happened. Built for the [Big Data Bowl 2026 prediction task](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction).

> **The numbers below come from simulated plays.** NFL tracking data can't be redistributed, so this repo includes a simulator that writes the same file format. These scores show that the code works. They say nothing about accuracy on real football.

| Simulated test games | RMSE (yards) |
|---|---:|
| Stand still | 3.200 |
| Constant velocity | 1.184 |
| Receiver meets ball | 1.115 |
| **Model** | **0.413** |

## Run it

```sh
pip install -r requirements.txt
python -m airtime.synth        # write simulated plays
python -m airtime.train        # train, then compare with the baselines
python -m airtime.export       # save sample plays for the viewer
python -m http.server -d viewer
```

Then open http://localhost:8000. Run the tests with `pytest`.

## Get the real data

1. Sign in to Kaggle, open the competition page and accept its rules.
2. Create an API token in your Kaggle account settings.
3. Run:

```sh
kaggle competitions download -c nfl-big-data-bowl-2026-prediction -p data/raw
unzip data/raw/*.zip -d data/raw
python -m airtime.train --data data/raw/train --out runs/real
python -m airtime.export --data data/raw/train --run runs/real
```

The loader was written from the published file format and has only been run on simulated files so far. If a column differs, it stops and names the missing one.

`data/` and `viewer/plays.json` are ignored by git. Keep it that way for real data, and check the competition rules before publishing a viewer that contains any.

## How it works

1. `data.py` flips every play to run left to right and collects each player's last second of motion.
2. A GRU summarizes each player's motion, and attention lets players react to each other.
3. The model predicts a *correction* to constant velocity, so before training it already equals that baseline.

## Decisions worth knowing

- **Games are split by date**: train on the earliest, tune on later ones, test once on the latest. A random split would leak, because plays from one game share players and tactics.
- **Baselines need no training.** "Receiver meets ball" uses only the landing spot, and on receivers it comes close to the model (0.31 against 0.23 yards average miss). The model earns its keep on defenders.
- **The viewer shows an even spread** from the model's best play to its worst.
- **A test proves the model can't see the future.** It scrambles the true paths and checks that predictions don't change.

## Next steps

- Train on the real data and replace the table above.
- Find where the model fails: by coverage, route and air time.
- Add player features such as height, weight and position.
