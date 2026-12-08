# Late fraud labels: catching more fraud while the reports are still on their way

Fraud is often confirmed weeks after the payment. Razorpay names this as one of the hard parts of fraud modelling in [its post on Vulcan](https://razorpay.com/blog/vulcan-how-razorpay-built-a-foundation-model-for-payment-decisions/). I tested how much it hurts, and what helps, on 590,540 real online payments.

**Finding: feeding each day's reviewed alerts back into the model's history and training labels caught 62.3% of fraud, up from 58.2%, at the same alert volume.** That is with a 30-day average reporting delay. The gain grew with the delay: 1.2 points at 7 days, 4.2 at 30 and 6.8 at 60.

The payments and fraud labels are real. The reporting delays are simulated, because the dataset doesn't say when each fraud was reported.

![Share of fraud caught by average reporting delay](results/late_labels_real.png)

## Results on real payments

Share of fraud caught with 100 alerts a day, on seven held-out weeks (4,684 frauds). Each figure averages three random draws of the delays.

| Method | 7-day average delay | 30 days | 60 days |
|---|---:|---:|---:|
| Ignore the delay | 65.1% | 58.2% | 52.8% |
| Wait until about 80% of fraud is reported | 65.7% | 60.0% | 54.7% |
| Correct for missing labels (EM) | 65.7% | 60.8% | 57.2% |
| **Feed back reviewed alerts** | **66.4%** | **62.3%** | **59.5%** |
| Feed back + correct | 66.2% | 62.1% | 59.3% |
| *Diagnostic: perfect training labels* | 66.3% | 62.7% | 60.5% |
| *Diagnostic: perfect history features* | 70.4% | 68.8% | 66.4% |

With instant labels for everything, the model catches 71.0%. There is more fraud than alerts on some days, so no method could exceed 91.6%.

| Gain from feeding back reviews | Points | 95% interval |
|---|---:|---:|
| 7-day delay | +1.2 | +0.8 to +1.7 |
| 30-day delay | +4.2 | +3.5 to +4.9 |
| 60-day delay | +6.8 | +5.7 to +7.8 |
| 30-day delay, and 20% of fraud never reported (two draws) | +4.3 | +3.5 to +5.1 |

The intervals come from resampling days.

## The method

Analysts already look at each day's alerts. This method uses their verdict from the next day:

- confirmed fraud updates the card and client history, and becomes a training label
- payments cleared as genuine lower the suspicion on that card and client

It needs no extra alerts and no new model. It does need every alert to be reviewed the same day.

## Where the delay hurts

A late report harms the system twice. Recent fraud looks genuine in the **training labels**, and it is missing from **history features** such as "recent fraud on this card". The two diagnostics repair one side at a time, using information a live system would not have.

At a 30-day delay, perfect history features gain 10.6 points and perfect training labels gain 4.5. Both matter, and history matters more.

## What didn't work

- **Adding the label correction on top of feedback** looked better in development (55.3% against 54.0%) but not on the held-out weeks. The simpler method is the one I'd use.
- **The simulation misled me about training labels.** I first ran this on simulated card payments, where perfect training labels gained about 1 point. On real payments they gain 4.5.
- **Most of the gap is still open.** At 30 days, feedback closes about a third of the distance to instant labels.

## How the test works

- **Data:** the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) training set, 590,540 payments over 182 days, 3.5% fraud. It is not included here. Kaggle's rules limit it to non-commercial use and don't allow sharing it.
- **Delays:** each fraud gets a random reporting delay (gamma, shape 2).
- **Time order:** the model retrains weekly on the past and scores the next seven days. Features use only what was known before that day.
- **Metric:** fraud caught at a fixed 100 alerts a day, since review capacity is limited.
- **Tuning:** methods were chosen on days 105 to 125. Days 133 to 181 were scored once, after the methods were fixed.
- **Client ID:** the data has none, so I approximate one from the card number code, billing region and the date the card was first seen.
- **Model:** scikit-learn gradient boosting, with the same settings for every method.

## Limits

- The delays are simulated and don't depend on the type of fraud. Real ones do.
- Reviews are assumed to be correct and finished the same day.
- Alerted payments still go through. Real systems may block them, which hides the outcome.
- [The data host says](https://www.kaggle.com/c/ieee-fraud-detection/discussion/101203) that after a chargeback, later payments linked to the same account are labelled fraud too. That makes card and client history more useful than it might be elsewhere.
- I left out the 339 `V` columns and the identity table, so this is not a leaderboard model.
- This is one company's data from before 2020, and it isn't Indian or UPI payments.
- It says nothing about what Razorpay does internally. They may already do this.

## Second test: simulated card payments

I ran the same idea on 1,754,155 simulated payments from the [Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/simulated-data-raw). Feedback gained 4.9, 8.0 and 6.7 points at 7, 30 and 60 days. Full tables are in `results/summary.txt`. The simulator makes every payment at a bad terminal fraudulent for 28 days, so I trust the real data more.

## Run it

**Real payments.** Open the [Kaggle notebook](https://www.kaggle.com/code/arushehehe/late-fraud-labels-on-real-payments), or join the competition, download `train_transaction.csv` and run:

```bash
pip install -r requirements.txt
python real_data/late_fraud_labels.py path/to/train_transaction.csv   # about 100 minutes on 4 cores
python real_data/chart.py
```

**Simulated payments.** The first run downloads about 130 MB. The files are pickles, so the code pins one exact commit.

```bash
python -m pytest
python run_experiment.py --split test                                  # about 30 minutes on 2 cores
python run_experiment.py --split test --delays 30 --never 0.2 --out test_never20
python summarise.py
```

## Layout

| Path | What it does |
|---|---|
| `real_data/late_fraud_labels.py` | the whole experiment on real payments, same code as the notebook |
| `results/real_summary.csv` | final numbers from the Kaggle run |
| `latelabels/`, `run_experiment.py`, `summarise.py` | the simulated version |
| `tests/` | checks that no feature can see a report before it arrives |

## Related work

- Yasui and Kato, [Learning Classifiers under Delayed Feedback with a Time Window Assumption](https://arxiv.org/abs/2009.13092)
- Chen et al., [Delayed Feedback Modeling via Label Correction](https://arxiv.org/abs/2202.06472)
- [Instance Incremental vs. Batch Learning in Delayed Label Environments](https://arxiv.org/abs/2409.10111), on fraud detection

Built with help from Claude (Anthropic) for the code and analysis. Not affiliated with Razorpay.
