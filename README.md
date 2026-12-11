# NHL Shots Model

In this project, I use NHL shot data to build an expected goals model. 
I started by comparing different machine learning approaches,
then narrowed my focus to boosting models and how well their predicted 
probabilities reflect actual scoring outcomes.

The current version is available in
[Modeling v0.3](<Notebooks/Modeling_v0_3.ipynb>). This notebook includes the
cleaning, feature engineering, modeling, and evaluation steps.

## Data

This project uses over one million NHL shot attempts from
[MoneyPuck](https://moneypuck.com/data.htm). The dataset includes spatial,
temporal, and contextual information, such as shot location, time since
the previous event, and the number of players on the ice.

The current model uses 79 features before categorical encoding.
MoneyPuck's own expected goals predictions are excluded from the inputs
and used separately to compare model performance.

Historical data covers [HISTORICAL SEASONS]. The later-season evaluation
uses [EVALUATION SEASON]. The included games cover [REGULAR SEASON,
PLAYOFFS, OR BOTH — MATCH THE DATA ACTUALLY USED].

## Cleaning

Because the aim of this project is to estimate scoring probability at the
time of a shot, I needed to distinguish between information available
before the outcome and information recorded afterward. Some features
contained less obvious sources of leakage that I identified during
earlier modeling and removed from the current version.

Other cleaning steps included standardizing column names and data types,
handling missing shooter handedness, and replacing placeholder values in
the time-on-ice columns with missing values.

I also adjusted home/away variables to describe the shooting and defending
teams. This allows the model to interpret the situation consistently,
regardless of which team takes the shot.

The original [cleaning notebook](Notebooks/cleaning-moneypuck.ipynb)
and [EDA notebook](Notebooks/eda-mp_shots.ipynb) are retained to show the
earlier work. The current modeling notebook includes its own preprocessing
and does not require running those notebooks first.

## EDA

Through EDA, I found that spatial, temporal, and contextual information
showed associations with scoring outcomes. The figures below come from
the original exploratory analysis.

### Spatial — Shot Location

Shot location provides information about both the distance and angle
relative to the net.

<img width="849" height="487" alt="Exploratory analysis of shot location" src="https://github.com/user-attachments/assets/276b5edb-6e11-443b-a0e5-edf1a2c10139" />

### Temporal — Time Between Events

The time between events helps describe how quickly a play develops.
Combined with changes in shot angle, this provides information about
situations where a goalie may need to reposition quickly.

<img width="592" height="465" alt="Exploratory analysis of temporal shot features" src="https://github.com/user-attachments/assets/b2c304ae-51b9-4daf-9202-a896163bf3af" />

### Contextual — Shot Type and Players on Ice

Contextual features describe the circumstances surrounding a shot,
including the shot type, number of players on the ice, and player
time on ice.

<img width="592" height="464" alt="Exploratory analysis of contextual shot features" src="https://github.com/user-attachments/assets/dd65cbfb-eda3-46fc-afba-a5c01d6ff256" />

## Modeling

Initial model selection focused on comparing different model classes,
including logistic regression, random forest, and XGBoost. Based on the findings
from that experimentation, I decided to evaluate the performance of three
different boosting models:

- XGBoost
- LightGBM
- CatBoost

For each model, I used a randomized hyperparameter search with three-fold
cross-validation.

The three models performed similarly in cross-validation. I selected
XGBoost without resampling for the final evaluation.

### Holdout Evaluation

The historical data was split at the shot level, with stratification to
maintain a similar proportion of goals across the splits. On the holdout
set, I compared XGBoost with MoneyPuck's predictions for the same shots.

| Model | ROC-AUC | Average precision | Log loss | Brier score |
|---|---:|---:|---:|---:|
| XGBoost | 0.82016 | 0.38299 | 0.19372 | 0.05189 |
| MoneyPuck | 0.80087 | 0.32003 | 0.20461 | 0.05490 |

This comparison included 168,923 shots. XGBoost performed better across
all four metrics, with higher ROC-AUC and average precision and lower
log loss and Brier score.

### Future-Season Evaluation

The historical holdout provides a useful comparison, but it does not show
how well the model performs on a later season. To examine this, I applied
the fitted model to [EVALUATION SEASON] without retraining and compared
its predictions with MoneyPuck on the same [SHOT COUNT] shots.

| Model | ROC-AUC | Average precision | Log loss | Brier score |
|---|---:|---:|---:|---:|
| XGBoost | [VALUE] | [VALUE] | [VALUE] | [VALUE] |
| MoneyPuck | [VALUE] | [VALUE] | [VALUE] | [VALUE] |

These results describe performance on the evaluated shots. I have not yet
estimated confidence intervals for the differences between the models.

### Probability Calibration

Because the goal is to estimate expected goals, I also examined how closely
the predicted probabilities matched the observed scoring rates. For example,
among shots assigned roughly a 10% chance of scoring, approximately 10%
should result in goals.

The notebook includes calibration plots for both models. These provide
additional context beyond ranking metrics such as ROC-AUC and average
precision.

A shot does not need to exceed the default 0.5 classification threshold to
contribute to expected goals. Each shot contributes its predicted probability,
and these probabilities can be summed across a collection of shots.

## Running the Notebook

1. Download the relevant shot data from
   [MoneyPuck](https://moneypuck.com/data.htm).
2. Open `Notebooks/Modeling v0.3.ipynb` in Jupyter or VS Code.
3. Install the Python packages imported at the beginning of the notebook.
   The workflow uses pandas, NumPy, scikit-learn, imbalanced-learn,
   XGBoost, LightGBM, CatBoost, Matplotlib, and joblib.
4. Update `DATA_PATH` and the future-season CSV path to match the locations
   of your local data files. The current notebook contains local Windows
   paths.
5. Set `USE_GPU` to match your available hardware.
6. Run the cells in order. Hyperparameter searches are the most
   computationally expensive part of the workflow.

Fitted searches are saved in the `models` directory relative to the
notebook's working directory.

## Limitations and Future Work

One limitation of the historical evaluation is that shots from the same
game can appear in both training and holdout data. Splitting at the game
level would better separate observations that share game conditions.

The future-season evaluation provides additional evidence of how the model
performs over time, although one season does not establish that the results
will remain consistent. I would like to extend this evaluation across more
seasons and estimate the uncertainty in the performance differences between
my model and MoneyPuck using game-level resampling.

On a practical level, I would also like to move the cleaning and modeling
functions into reusable Python modules to make the project easier to run
and maintain.

## Earlier Versions

This project went through several iterations. An intermediate version
included features with known data leakage and is preserved on the
[archive branch](https://github.com/chrischoi7/nhl-shots/tree/archive/leaky-experiment)
to document that stage of the work. Its results are superseded.

The earlier modeling notebook and capstone report/presentation describe
previous versions rather than the current model.

## Credit

All shot data and benchmark expected goals predictions were obtained from
[MoneyPuck](https://moneypuck.com/data.htm).