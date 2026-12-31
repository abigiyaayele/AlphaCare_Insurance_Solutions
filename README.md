# AlphaCare: motor insurance risk and price review

Which customers claim more, does the price already reflect it, and who could be offered a lower
premium? This project answers those questions with tested code, from download to dashboard.

> **About the data.** AlphaCare is the fictional South African insurer from the original 2024
> exercise. Its data file was never committed and is not public. The project now uses
> [real, public records](#data) from an unnamed French insurer. The results describe that company,
> not AlphaCare or South Africa.

## Results in one minute

| Question | Answer |
| --- | --- |
| Does risk differ by region? | **Yes.** Claims range from 13.3 to 15.7 per 100 cars. The difference holds in both halves of the customers and after comparing like with like. |
| Does risk differ by area code? | **Yes.** From 12.9 to 17.0 claims per 100 cars, though the evidence is weaker in one half of the customers. |
| Does profit differ by area? | **In euros, yes. As a share of premium, not shown.** Riskier areas already pay more, so claims take 32% to 38% of premium everywhere. |
| Do women and men differ in risk? | **Not shown.** 13.7 against 14.3 claims per 100 cars, and no difference at all like for like. The data would reveal a gap of about 9% or more. |
| Can a model beat the insurer's price? | **No.** The current price ranks customers by claim cost better than, or as well as, every model tried. |
| Who could pay less? | **Cars 14 years or older with at most one optional cover.** Claims took 17% of their premium, against 33% overall. Worth a pilot, not yet a blanket cut. |

![Claims per 100 cars and claims as a share of premium, by region](reports/figures/risk_by_region.png)

## Business problem

The brief was to study past claims, improve marketing, and find low-risk customers who could be
offered a lower premium.

- **Who uses this:** pricing managers (where is the price wrong?), marketing (whom to approach?),
  and compliance (does gender play a part?).
- **Main measures:** claims per 100 cars, average claim, and the loss ratio, which is claims paid
  divided by premium.
- **Success means** each question gets an answer with its uncertainty, tested on customers who
  played no part in forming the answer.

## Data

[CASdatasets](https://github.com/dutangc/CASdatasets) is a public collection for actuarial teaching
(GPL). The pipeline downloads two files, pinned to one commit and checked by checksum. They are not
stored in this repository.

| File | Content |
| --- | --- |
| `fremotor1prem0304a` | One row per car and year: driver, car, region, area code, and the premium for each cover |
| `fremotor1sev0304a` | One row per claim: date, cover, and amount paid |

After cleaning: **32,114 cars, 17,155 contracts and 4,534 claims in 2003**, with €13.5 million in
premiums and €5.5 million in claims.

### Why the 2004 records are not used

The files cover 2003 and 2004, but most of 2004 does not look observed:

- **Copies.** 62% of the 2004 claims are numbered 1,000,000 plus another claim's number. Of the
  2,218 whose original is in the file, all have the same cover, the typical payment is 2% higher,
  and 93% of the originals are from 2003.
- **Random links.** 48% of the other 2004 damage claims belong to cars that never bought damage
  cover. Picking cars at random would give 50%. In 2003 the figure is 6%.

![Share of claims on cars without the matching cover](reports/figures/authenticity.png)

Training on 2003 and testing on 2004 would have scored a model on its own training claims.

## How it works

```mermaid
flowchart LR
    A[Pinned public files] --> B[Checksum and data checks]
    B --> C[Authenticity check]
    C --> D[One row per car, 2003]
    D --> E[Hypothesis tests]
    D --> F[Claim models]
    D --> G[Segments and price review]
    E & F & G --> H[Reports and charts]
    F & G --> I[Saved models]
    H & I --> J[Dashboard and scoring]
```

### Hypothesis tests

Region, area and gender are each tested on claim frequency, claim cost, margin and loss ratio.

- **Several cars can share a contract**, so standard errors are clustered by contract.
- **Twelve tests are run**, so p-values are corrected with Holm's method.
- **Claim costs are very skewed.** One claim of €632,893 is 12% of the year's total. Each car's
  claims are capped at €20,000 for comparisons, and the frequency and margin results are repeated
  with a permutation test.
- **Every test is repeated on two separate halves** of the customers.

The regional margin result depends on the cap: without it, the difference is not detectable
(p = 0.84). See [`hypothesis_tests.csv`](reports/hypothesis_tests.csv).

### Claim models

Models are scored only on contracts they never saw (five folds, with settings chosen inside the
training part). Gini measures how well a method ranks customers by claim cost: 0 is random.

| Method | Gini for cost (95% interval) | Gap to insurer's price (95% interval) |
| --- | --- | --- |
| **Insurer's price** | **0.258** (0.22 to 0.29) | |
| Cost model (Tweedie GLM) | 0.232 (0.20 to 0.26) | −0.025 (−0.054 to 0.000) |
| Poisson GLM | 0.217 (0.18 to 0.25) | −0.041 (−0.068 to −0.015) |
| Boosted trees | 0.210 (0.17 to 0.25) | −0.048 (−0.076 to −0.019) |
| Baseline: number of covers held | 0.150 (0.12 to 0.18) | −0.108 (−0.145 to −0.073) |

The Poisson GLM explains only 2.6% of the variation in claim counts, which is normal for a single
year of car claims. Its average predictions are accurate, so it is used to explain risk. The biggest
factors are holding windscreen cover, a poor bonus-malus record, and professional use.

![Predicted against actual claims](reports/figures/calibration.png)
![Largest effects in the claim model](reports/figures/relativities.png)

**Gender is not used in any model.** EU law has barred it from insurance pricing since December 2012
([Court of Justice, C-236/09](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:62009CJ0236)).

### Segments and price review

A shallow decision tree finds six segments on one half of the contracts. The other half shows how
they really behave.

![Claims as a share of premium by segment](reports/figures/segments.png)

## Recommendations

1. **Pilot a lower premium for older cars with little cover** (about 2,200 cars, €246 average
   premium). The cautious end of the evidence supports a cut of up to 12%. At that size the segment
   must grow by about 17% to earn the same margin, before other costs.
2. **Run it as a randomised test.** This data cannot show how many customers a lower price attracts.
3. **Do not reprice regions or areas.** Their extra risk is already in the premium.
4. **Do not replace the current price with these models.** They do not rank customers better.

Why only a pilot: if all six segments are tested at once with a strict correction, and the flat
service fee is left out of the premium, no segment clears the bar
([`price_review_segments.csv`](reports/price_review_segments.csv)).

## Run it

You need Python 3.11 to 3.13 and about 1 GB of disk. The pipeline takes about one minute.

```bash
git clone https://github.com/abigiyaayele/AlphaCare_Insurance_Solutions.git
cd AlphaCare_Insurance_Solutions
make setup       # create .venv and install pinned packages
make pipeline    # download, check, analyse, train, write reports/
make dashboard   # open http://localhost:8501
```

Without `make`, run the commands listed in the [`Makefile`](Makefile). No keys or passwords are
needed. Settings are in [`configs/default.yaml`](configs/default.yaml).

With Docker (the first start builds the results):

```bash
docker build -t alphacare .
docker run --rm -p 8501:8501 alphacare
```

With [DVC](https://dvc.org), which re-runs only the stages whose inputs changed:

```bash
.venv/bin/pip install -e ".[dvc]"
source .venv/bin/activate && dvc repro
```

![Dashboard](docs/images/dashboard.png)

### Score new cars

```bash
make score    # alphacare score examples/new_cars.csv
```

```text
   car_id  premium  expected_claims_per_100  claims_for_price_paid  price_band  unknown_category
example-1    245.0                     6.36                   0.92           2             False
example-2    520.0                    22.64                   1.03           3             False
example-3    690.0                    29.56                   0.96           2             False
```

Price band 1 has the lowest claims for the price paid, and band 5 the highest. The example cars are
invented. Files with missing columns or impossible values are refused with an explanation.

## Tests

```bash
make test
make lint
```

The 56 tests cover data checks, the claim-copy detector, false-alarm rates of the statistical tests,
leakage between folds, saved models, bad scoring files, the dashboard, and the whole pipeline on an
invented portfolio. On every pull request, GitHub Actions runs them on three Python versions,
runs the full pipeline on the real files, and builds and runs the Docker image.

## Project structure

```text
configs/default.yaml        every setting that changes a result
src/alphacare/
  data/                     download, load, validate, authenticity, portfolio
  analysis/                 group summaries, hypothesis tests, segments
  models/                   claim models, price review
  pipeline.py  cli.py       the four stages and the command line
  scoring.py                score new cars
  audit_2024.py             what the original notebooks did and did not show
dashboard.py                Streamlit dashboard
dvc.yaml                    the same stages for DVC
reports/                    result tables and charts, rebuilt by the pipeline
notebooks/archive_2024/     the original notebooks, unchanged
tests/
```

## Technology choices

| Tool | Why |
| --- | --- |
| statsmodels | Regression with contract-clustered standard errors |
| scikit-learn | Generalised linear models are the standard, explainable choice for insurance prices |
| LightGBM | Checks whether a flexible model finds anything the simple one misses. It did not |
| Streamlit | A dashboard for pricing staff, without a separate web front end |
| DVC | Part of the original brief. Optional: `make pipeline` does the same work |

There is no web API, because prices are reviewed in batches and nothing here needs live answers.

## The original 2024 work

`make audit` reads the archived notebooks and confirms four problems: the province test compared
cover types instead of claims, the zip-code test compared marital status, the gender test stopped
with an error, and no premium model was trained. Their saved averages do show claims at about 105%
of premium in the South African file.

## Limitations

- **One year, one insurer, France, 2003.** Do not apply the figures elsewhere or today.
- **Time insured is not recorded.** A car insured for one month counts like one insured all year.
- **Claims history may include the same year.** Drivers with a bonus-malus of 62, the value just
  after a first at-fault claim, claimed more often in 2003 than their neighbours. Some records may
  therefore date from after the claim, which would flatter the models a little.
- **Service claims, commissions and running costs are missing**, so real margins are lower.
- **Associations, not causes.** An older car does not make somebody a safer driver.
- **The pilot segment was tested once** on 1,100 cars. The cut size is a starting point.

Next steps with better data: a second genuine year, exact insured periods, and quotes that customers
turned down, which would show how demand reacts to price.
