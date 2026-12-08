
# Late Fraud Labels: How to Catch More Fraud Even When Reports Arrive Late

Fraud isn't always reported when it happens. A payment might look completely normal today, only to be confirmed as fraudulent weeks later.

This is one of the challenges Razorpay discusses in its [Vulcan blog post](https://razorpay.com/blog/vulcan-how-razorpay-built-a-foundation-model-for-payment-decisions/). It got me curious: **How much does this delay actually affect fraud detection, and can we do something about it without building an entirely new model?**

To find out, I ran experiments on 590,540 real online payment records.

**The main finding: feeding analysts' daily fraud review decisions back into the model helped catch 62.3% of fraud, compared to 58.2% with the basic approach, at the same alert volume.**

That's a 4.2 percentage-point improvement with an average reporting delay of 30 days. The longer the delay, the bigger the improvement:

- 7-day delay: +1.2 percentage points
- 30-day delay: +4.2 percentage points
- 60-day delay: +6.8 percentage points

One important distinction: the payment records and fraud labels are real, but the reporting delays are simulated. The original dataset doesn't contain information about when each fraud was actually reported.

![Share of fraud caught by average reporting delay](results/late_labels_real.png)

## Results on real payment data

I compared different approaches using a fixed limit of 100 alerts per day. This keeps the comparison fair because every method works with the same review capacity.

The results below are averages across three random delay simulations, evaluated on seven weeks of held-out data containing 4,684 fraudulent transactions.

| Method | 7-day delay | 30-day delay | 60-day delay |
|---|---:|---:|---:|
| Ignore reporting delays | 65.1% | 58.2% | 52.8% |
| Wait until ~80% of fraud is reported | 65.7% | 60.0% | 54.7% |
| Correct for missing labels (EM) | 65.7% | 60.8% | 57.2% |
| **Feed back reviewed alerts** | **66.4%** | **62.3%** | **59.5%** |
| Feed back + label correction | 66.2% | 62.1% | 59.3% |
| *Diagnostic: perfect training labels* | *66.3%* | *62.7%* | *60.5%* |
| *Diagnostic: perfect history features* | *70.4%* | *68.8%* | *66.4%* |

For context, with instant fraud labels, the model catches 71.0% of fraud. The theoretical maximum under the 100-alert limit is 91.6%, since some days have more fraudulent transactions than available alerts.

### How much does feeding back reviews help?

| Average reporting delay | Improvement | 95% confidence interval |
|---|---:|---:|
| 7 days | +1.2 points | +0.8 to +1.7 |
| 30 days | +4.2 points | +3.5 to +4.9 |
| 60 days | +6.8 points | +5.7 to +7.8 |
| 30 days, with 20% of fraud never reported (two draws) | +4.3 points | +3.5 to +5.1 |

The confidence intervals are calculated by resampling days.

## What I actually changed

The idea behind the approach is fairly simple. Fraud analysts already review the alerts generated every day. Instead of letting those decisions stay separate from the model, I used them to update what the model knows.

The process works like this:

- **When a payment is confirmed as fraud:** Update the card and client history, and use the transaction as a confirmed fraud example for future training.
- **When a payment is cleared as genuine:** Reduce the suspicion associated with that card and client.

These decisions are fed back into the system the following day.

This doesn't require additional alerts or a completely new model. It uses information that analysts are already generating.

The main requirement is that every alert gets reviewed on the same day.

## Why do delayed reports affect fraud detection so much?

There are actually two problems happening at the same time.

**1. The model learns from incomplete training labels.**

A fraudulent payment that hasn't been reported yet may still be marked as genuine. The model can end up learning from incorrect or incomplete information.

**2. The model's transaction history is incomplete.**

Features such as recent fraud activity on a particular card or client become less reliable because recently confirmed fraud hasn't arrived in the system yet.

To understand how much each problem contributes, I ran two additional diagnostic experiments. These use information that wouldn't be available in a real-time system, so they're meant to show where the performance gap comes from rather than represent deployable solutions.

At a 30-day delay:

- Perfect training labels improve fraud detection by 4.5 percentage points.
- Perfect history features improve it by 10.6 percentage points.

Both problems matter, but the missing information in transaction history appears to have a bigger impact.

## What didn't go as expected

Not every approach I tested improved the results. A few findings were particularly interesting.

**Combining feedback with label correction didn't help on the final test data.**

During development, the combined approach performed better (55.3% compared to 54.0%). However, that improvement didn't carry over to the held-out weeks. The simpler feedback approach performed better, so that's the one I'd choose.

**The simulated dataset gave me a different picture.**

I initially tested the idea using simulated card payments. In that experiment, having perfect training labels improved performance by only about one percentage point.

When I repeated the analysis on real payment data, the improvement was 4.5 points.

This was a good reminder that results from synthetic data don't always translate to real-world behaviour.

**There's still a significant gap to close.**

Even after feeding back analyst reviews, the model only recovers about a third of the performance gap between delayed and instant fraud labels at a 30-day delay.

So while the approach helps, it doesn't completely solve the problem.

## How I ran the experiment

Here are the main details behind the experiment:

- **Dataset:** [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection), containing 590,540 transactions across 182 days, with a fraud rate of 3.5%.
- **Reporting delays:** I simulated a random delay for every fraudulent transaction using a gamma distribution with a shape parameter of 2.
- **Time-based evaluation:** The model retrains every week using past data and then predicts fraud for the following seven days. Features only use information that would have been available before each prediction day.
- **Evaluation metric:** Percentage of fraud caught within a limit of 100 alerts per day.
- **Parameter tuning:** I selected the approaches using days 105–125. The final evaluation was performed once on days 133–181, after all methods were fixed.
- **Client identification:** The dataset doesn't provide a client ID, so I created an approximate one using the card number code, billing region and the date the card was first observed.
- **Model:** Scikit-learn Gradient Boosting, with the same settings across all approaches.

The dataset is not included in this repository. Kaggle's rules restrict it to non-commercial use and do not allow redistribution.

## Limitations and things to keep in mind

There are a few important limitations to this experiment:

- **The reporting delays are simulated.** In reality, reporting delays can vary depending on the type of fraud. My simulation doesn't account for that.
- **Analyst decisions are assumed to be accurate.** I assume every alert is reviewed correctly and the decision is available the same day.
- **Alerted payments are still processed.** In real fraud systems, flagged payments may be blocked, which makes their eventual outcomes harder to observe.
- **The dataset has a particular labelling behaviour.** According to [this Kaggle discussion](https://www.kaggle.com/c/ieee-fraud-detection/discussion/101203), later transactions linked to an account may also be labelled as fraud after a chargeback. This could make card and client history more useful in this dataset than in other environments.
- **Some columns were excluded.** I left out the 339 `V` columns and the identity table, so this isn't intended to be a leaderboard-optimised model.
- **The data is old and comes from a single source.** It predates 2020 and doesn't represent Indian payment systems or UPI transactions.
- **This is an independent experiment.** It doesn't tell us what Razorpay does internally. They may already use similar techniques.

## A second experiment: simulated card payments

I also tested the same approach on 1,754,155 simulated transactions from the [Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/simulated-data-raw).

The feedback approach improved fraud detection by:

- 7-day delay: +4.9 percentage points
- 30-day delay: +8.0 percentage points
- 60-day delay: +6.7 percentage points

The complete results are available in `results/summary.txt`.

However, this simulator has its own assumptions. For example, every payment made at a fraudulent terminal is considered fraudulent for 28 days. Because of this, I put more weight on the results from the real payment dataset.

## Running the experiments

You can reproduce both experiments using the code in this repository.

### Real payment data

You can start with the [Kaggle notebook](https://www.kaggle.com/code/arushehehe/late-fraud-labels-on-real-payments).

Alternatively, join the competition, download `train_transaction.csv`, and run:

```bash
pip install -r requirements.txt

python real_data/late_fraud_labels.py path/to/train_transaction.csv

python real_data/chart.py
```

The main experiment takes approximately 100 minutes on 4 CPU cores.

### Simulated payment data

The first run downloads approximately 130 MB of data. The dataset files are stored as pickles, so the code pins an exact commit to keep the results reproducible.

```bash
python -m pytest

python run_experiment.py --split test

python run_experiment.py --split test --delays 30 --never 0.2 --out test_never20

python summarise.py
```

The main experiment takes approximately 30 minutes on 2 CPU cores.

## Repository structure

| Path | Description |
|---|---|
| `real_data/late_fraud_labels.py` | Runs the complete experiment on real payment data. Uses the same code as the Kaggle notebook. |
| `results/real_summary.csv` | Final results from the real-data experiment. |
| `latelabels/`, `run_experiment.py`, `summarise.py` | Implementation of the simulated-data experiment. |
| `tests/` | Tests that check whether any feature accidentally uses a fraud report before it actually arrives. |

## Related work

A few papers and resources that helped put this problem into context:

- Yasui and Kato, [Learning Classifiers under Delayed Feedback with a Time Window Assumption](https://arxiv.org/abs/2009.13092)
- Chen et al., [Delayed Feedback Modeling via Label Correction](https://arxiv.org/abs/2202.06472)
- [Instance Incremental vs. Batch Learning in Delayed Label Environments](https://arxiv.org/abs/2409.10111), which also explores delayed labels in fraud detection.

---

**Not affiliated with Razorpay.**

## Author

**Arushi**
