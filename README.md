> **Archived experiment — known data leakage**
>
> This branch preserves an intermediate modeling experiment with a known
> feature leakage issue. Its results are superseded.
> The README below describes the original capstone and has not been
> updated to describe this intermediate experiment.

# NHL Shots Model

The National Hockey League represents the highest level of competition in ice hockey.  When compared to other major professional sports, the NHL lacks much of the high level analytics that are currently reshaping how games like basketball, football, and baseball are played. In this project, I will build a model that starts to lay some of the groundwork for understanding what factors play into the success of an NHL team, starting with shots. This project focuses on modeling goal outcomes in NHL shot data, with particular emphasis on handling class imbalance, evaluating model performance, and comparing different machine learning approaches. While the primary objective was technical, if small adjustements are made to the model, it could have practical applications such as aiding coaching staff in setting up plays, using aggregated goal probabilities to generate an expected goals statistic, and provide insight into the individual skills of players/goalies relative to the expected outcomes provided by the model.

## Data
This project used over 1 million shots taken in the regular season between 2015 and 2024 with over 100 engineered features to capture spatial, temporal, and contextual data. This data was pulled from ([moneypuck.com](https://moneypuck.com/data.htm)).

## Cleaning
[Cleaning Notebook](https://github.com/chrischoi7/nhl-shots/blob/main/Notebooks/cleaning-moneypuck.ipynb)

Because the aim of this project is to predict the outcome of a shot, substantial preprocessing was necessary to ensure consistency and accuracy. Outside of normalizing naming conventions and adjusting the data types of variables, there were a few more notable challenges that I faced while cleaning the data.
This dataset included a lot of contextual information for every shot. This meant that there were a lot of columns that needed to be dropped to prevent data leakage, including some less obvious features that only became apparent after early modeling.
Rare categories that required grouping prior to encoding to prevent too many columns.
Some features (notably those that include “timeonice”) had already had missing values filled, although the filled values presented significant outliers. After identifying these features I was able to adjust the values to be less disruptive.

## EDA
[EDA Notebook](https://github.com/chrischoi7/nhl-shots/blob/main/Notebooks/eda-mp_shots.ipynb)

Through EDA I found spatial, temporal, and contextual data were all significant when determining the likelihood of a shot resulting in a goal.

#### Spatial - X/Y coordinates of shot
<img width="849" height="487" alt="Screenshot 2026-03-31 at 9 34 07 AM" src="https://github.com/user-attachments/assets/276b5edb-6e11-443b-a0e5-edf1a2c10139" />

#### Temporal - Time between events
<img width="592" height="465" alt="Screenshot 2026-03-31 at 9 51 48 AM" src="https://github.com/user-attachments/assets/b2c304ae-51b9-4daf-9202-a896163bf3af" />

*Shot angle plus rebound speed is an engineered feature that combines the change in angle from one shot to another, and the time between the two shots.*

#### Contextual - Shot type, players on ice, player time on ice, etc.
<img width="592" height="464" alt="Screenshot 2026-03-31 at 9 52 28 AM" src="https://github.com/user-attachments/assets/dd65cbfb-eda3-46fc-afba-a5c01d6ff256" />

*Contextual data made up a majority of the features used in this model*


## Modeling
This section will be updated to describe the intermediate modeling
experiments and their recorded findings.


## Credit
All data used in this project was pulled from moneypuck.com.


