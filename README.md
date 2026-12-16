# Predictive Maintenance for Jet Engines

[![CI](https://github.com/yumnahayaaqilah/predictive-maintenance-rul/actions/workflows/ci.yml/badge.svg)](https://github.com/yumnahayaaqilah/predictive-maintenance-rul/actions/workflows/ci.yml)

**This project predicts how many flights a jet engine has left, shows how sure it is, and plans which engines to service first when the workshop is full.**

Service an engine too early and you throw away useful life. Service it too late and it fails. I trained the model on NASA's simulated engine data, then tested whether its predictions lead to cheaper maintenance decisions.

![Predicted and true remaining life of one engine, with a 90% interval](docs/images/engine_life.png)

*One engine from first flight to failure, predicted by models that never saw it during training. It is the middle engine of 100 when ranked by error, so it is a typical case and not the best one.*

## Results

| Question | Answer |
|---|---|
| **How accurate is it?** | An error (RMSE) of 11.85 flights on NASA's official test set. Always guessing the average gives 41.94. |
| **Does it save money?** | In simulation, maintenance costs 23–46% less than servicing engines at a fixed age. The range depends on the cost assumptions. |
| **Can you trust the interval?** | Partly. The 90% interval held for 84 of 100 test engines, and for all 21 engines predicted to be closest to failure. |
| **Does it run as a service?** | Yes. FastAPI in Docker, tested on every push. 95% of predictions return within 11 ms for a single user. |

**What I learned:** most of the saving comes from predicting remaining life at all. Planning ahead with an optimizer adds 2–6% over a well-tuned simple rule. How much you save depends far more on the value of unused engine life than on the cost of a failure.

## How it works

```mermaid
flowchart LR
    A[Sensor readings<br/>last 50 flights] --> B[3 LSTMs<br/>averaged]
    B --> C[Flights left<br/>+ 90% interval]
    C --> D[OR-Tools scheduler<br/>limited workshop slots]
    D --> E[Which engine,<br/>and when]
```

The scheduler plans from the **lower** end of the interval, so an engine with an uncertain prediction can be serviced before one with a shorter but more certain estimate.

## Try it

You only need Docker. The build downloads the trained models from this repository's [release](https://github.com/yumnahayaaqilah/predictive-maintenance-rul/releases/tag/lstm-ensemble-v1).

```bash
git clone https://github.com/yumnahayaaqilah/predictive-maintenance-rul.git
cd predictive-maintenance-rul
docker build -t rul-api .
docker run --rm -p 8000:8000 rul-api
```

Open http://127.0.0.1:8000/docs and send this to `POST /schedule`. Three engines need service at the same time, but the workshop has two slots:

```json
{
  "engines": [
    {"engine": "A", "rul": 40, "lower": 35, "upper": 45},
    {"engine": "B", "rul": 40, "lower": 35, "upper": 45},
    {"engine": "C", "rul": 40, "lower": 35, "upper": 45}
  ],
  "capacity": 2
}
```

The plan moves engine A five flights earlier so that none of them has to wait:

```json
{
  "schedule": [
    {"engine": "A", "period": 4, "cycles_from_now": 20},
    {"engine": "B", "period": 5, "cycles_from_now": 25},
    {"engine": "C", "period": 5, "cycles_from_now": 25}
  ],
  "estimated_cost": 3.5,
  "period_cycles": 5,
  "horizon_periods": 16
}
```

| Endpoint | What it does |
|---|---|
| `GET /health` | Reports the status and model version |
| `POST /predict` | Takes the recent flights of one engine and returns its remaining life with an interval |
| `POST /schedule` | Takes many engines and returns a maintenance plan with its estimated cost |

## Data and validation

I used subset FD001 of [NASA C-MAPSS](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data): 100 training engines recorded from first flight to failure, and 100 test engines that stop before failure. One cycle is one flight.

- **Split by engine.** An engine is never in both training and validation. Splitting by row would leak its future into training.
- **Test set opened once.** All model choices were made with 5-fold cross-validation on the training engines.
- **Remaining life is capped at 125 flights.** Early in life the sensors show little wear, so larger numbers are hard to tell apart.
- **14 of 21 sensors are used.** The other 7 are constant or add no accuracy.

## Detailed results

### Prediction

| Model | RMSE, validation | RMSE, official test | MAE, test | NASA score, test |
|---|---|---|---|---|
| Always the average | 41.67 | 41.94 | 34.83 | 33,354 |
| Linear regression | 16.46 | 16.16 | 13.24 | 383 |
| 1D-CNN | 13.40 | 12.54 | 9.20 | 228 |
| LightGBM | 11.83 | 12.09 | 8.55 | 225 |
| **Average of 3 LSTMs (final)** | **10.06** | **11.85** | **8.37** | **218** |

Lower is better. Errors are in flights, against the capped remaining life. Against the uncapped value, the final model's test RMSE is 13.26. The NASA score punishes late predictions more than early ones.

I chose the LSTMs from validation, before opening the test set. On the test set their lead over LightGBM is too small to call one better.

### Uncertainty

The intervals come from conformal prediction, with a separate width for each range of predicted life.

| Predicted flights left | Test engines | Inside the 90% interval | Average width |
|---|---|---|---|
| Under 25 | 21 | 100% | 9.6 |
| 25–50 | 11 | 73% | 16.9 |
| 50–75 | 12 | 83% | 31.7 |
| 75–100 | 20 | 85% | 55.9 |
| Over 100 | 36 | 78% | 27.9 |
| **All** | **100** | **84%** | **28.9** |

In validation the coverage was 89.8%. I did not readjust the intervals after seeing the test result, because that would turn the test set into training data.

### Maintenance decisions

I replayed 100 engines over their whole lives with a workshop that takes 2 engines every 5 flights. A service costs 1, a failure costs 10, and each unused flight costs 0.01. Every policy was tuned on 50 engines and scored on the other 50, then the halves were swapped.

| Policy | Cost per 100 engines | Failures | Unused flights per engine | Saving |
|---|---|---|---|---|
| Fixed age | 197.4 | 1.4 | 85.6 | |
| Service below a predicted remaining life | 136.0 | 0.9 | 28.1 | 31% |
| **OR-Tools plan** | **129.1** | **0.6** | **24.3** | **35%** |

The costs are my own assumptions, so I changed them and tuned every policy again. The ranking never changed, but the size of the saving did:

![Saving for different failure costs and different costs of unused life](docs/images/cost_sensitivity.png)

With 3 workshop slots the saving is 41%, and the OR-Tools lead over the simple rule shrinks to 2%. It helps most when engines have to queue.

### API speed

Measured with Locust against the Docker container on a laptop (Intel i5-12450H, 16 GB RAM). Users send requests without pausing.

| Simultaneous users | `/predict` median | `/predict` 95th percentile | Requests per second | Failed |
|---|---|---|---|---|
| 1 | 8 ms | 11 ms | 89 | 0 |
| 10 | 130 ms | 170 ms | 79 | 0 |
| 50 | 640 ms | 840 ms | 80 | 0 |

The first version took 61 ms per prediction. PyTorch was splitting a very small model across many CPU threads. Limiting it to one thread made predictions almost 8 times faster. Both runs are in [`loadtest/`](loadtest).

## Assumptions and limits

- **The data is simulated** and has one type of failure. Real engines would need new training and validation.
- **The workshop and all costs are my assumptions**, not NASA data. The savings are simulation results, not money saved at a real airline. The cost of adding a workshop slot is not included.
- **Short-lived engines are the hard case.** The model tends to overestimate them in the middle of their lives.
- **The models had unequal tuning:** 20 settings for LightGBM, and 8 each for the CNN and LSTM. The best LSTM setting sits at the edge of the search range, so a better one may exist.
- **Every training engine starts at flight 1.** The model uses the flight number, so an engine with an unknown history would be a problem.
- **The intervals hold on average, not for every engine.** Coverage fell from 90% in validation to 84% on the test set.

## Related work

This project builds on ideas others have published. Conformal intervals on C-MAPSS were studied by [Javanmardi and Hüllermeier (2023)](https://doi.org/10.36001/ijphm.2023.v14i2.3417). Maintenance scheduling from uncertain predictions was studied by [de Pater et al. (2022)](https://doi.org/10.1016/j.ress.2022.108341) and [Mitici et al. (2023)](https://doi.org/10.1016/j.ress.2023.109199), and judging predictions by maintenance cost by [Kamariotis et al. (2024)](https://doi.org/10.1016/j.ress.2023.109723).

Similar open-source projects include [Maintadapt-rul](https://github.com/HajibagheriLabs/Maintadapt-rul), [rul-predictive-maintenance](https://github.com/HermosuraM/rul-predictive-maintenance), and [industrial-ai-maintenance-platform](https://github.com/Juven14s/industrial-ai-maintenance-platform). What I did not find in the ones I read is a replay of a whole fleet that shares one limited workshop, so that engines have to queue, or a test that separates the effect of failure cost from the effect of unused life.

## Run it yourself

Requires Python 3.11.

```bash
conda create -n rul python=3.11 -y
conda activate rul
pip install -r requirements.txt
pip install jupyter
python -m pytest
```

Download C-MAPSS from NASA and put `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` in `data/raw/`. Then run the notebooks in order:

| Notebook | What it does |
|---|---|
| `01_eda` | Explores the data and chooses sensors and the cap |
| `02_features_baseline` | Builds features and the first baselines |
| `03_models` | Tunes and compares LightGBM, 1D-CNN, and LSTM |
| `04_uncertainty` | Builds the intervals, trains the final models, and opens the test set |
| `05_policy_simulation` | Simulates the workshop and compares the policies (about 30 minutes) |

```text
src/            Data, features, models, intervals, scheduler, simulation
src/api/        FastAPI service
configs/        Cost assumptions
tests/          51 tests, also run in CI
loadtest/       Locust scenario and results
docs/           README figures and the script that draws them
```

## License

Code: [MIT](LICENSE). Data: A. Saxena and K. Goebel, NASA. The damage model is described in [Saxena et al. (2008)](https://doi.org/10.1109/PHM.2008.4711414). That paper's printed formula for the score swaps its two constants compared with its own text. I followed the text, which punishes late predictions more.
