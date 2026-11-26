# TSMC-Depression-Anxiety

**A New Thai Social Media Corpus for Depression and Anxiety Detection with Fine-grained Emotion Intensity Annotations**

---

## Overview

This corpus contains chronological tweets from Thai users, where each user is labelled for the presence or absence of depression and anxiety. Each tweet is further annotated with emotion-intensity scores across 26 fine-grained emotion categories, labelled manually by human experts.

### Dataset Files

| File | Description |
|------|-------------|
| `Dataset/users.csv` | One row per user with depression and anxiety labels |
| `Dataset/timelines_all.csv` | Chronological tweets per user with emotion-intensity labels with all emotions annotated by annotator |
| `Dataset/timelines_ds.csv` | Chronological tweets per user with emotion-intensity labels aggregated using Dawid-Skene algorithm |
| `Dataset/high_agreement_subset/subset_majority_intensity.csv` | High-agreement subset: 913 tweets with emotion-intensity labels for eight Plutchik emotions, aggregated by majority vote |
| `Dataset/high_agreement_subset/subset_dawidskene_intensity.csv` | High-agreement subset: the same tweets with emotion-intensity labels aggregated using Dawid-Skene algorithm |

**Label encoding** — the users file contains both gold string labels (`gold_depression`: `"depressed"`/`"none"`, `gold_anxiety`: `"anxious"`/`"none"`) and binary labels (`depression`/`anxiety`: `0` = absent, `1` = present).

**Privacy** — all personally identifiable information has been replaced with pseudonyms, including names, addresses, dates, places of work or study, job titles, salaries, phone numbers, email addresses, social media handles, user mentions, URLs, IP addresses, and other personal details.

---

## Usage

### Requirements

```bash
pip install pandas
```

### 1. Import the Dataset

```python
import pandas as pd

# Load user-level labels
users = pd.read_csv("Dataset/users.csv", index_col=0)

# Load tweet timelines with emotion-intensity labels
# created_date has mixed UTC offsets (e.g. +00:00, +01:00) — read as string first,
# then convert with utc=True to normalise everything to a single UTC-aware dtype
timelines = pd.read_csv("Dataset/timelines_ds.csv", index_col=0)
timelines["created_date"] = pd.to_datetime(timelines["created_date"], utc=True)

print(users.head())
print(timelines.head())
```

**Users file columns:** `participant_id`, `gold_depression`, `gold_anxiety`, `depression`, `anxiety`
- `participant_id`: string identifier in the format `participant_0`, `participant_1`, …
- `gold_depression` / `gold_anxiety`: string labels — `"depressed"` / `"none"` and `"anxious"` / `"none"`
- `depression` / `anxiety`: binary labels — `0` = absent, `1` = present

**Timelines file columns:** `participant_id`, `created_date`, `anonymised_text`, followed by 26 emotion-intensity columns (scores range from **0.0 to 1.0**): `admiration`, `amusement`, `anger`, `annoyance`, `anticipation`, `approval`, `confusion`, `curiosity`, `desire`, `disapproval`, `disgust`, `disappointed`, `excitement`, `fear`, `gratitude`, `grief`, `joy`, `love`, `nervousness`, `optimism`, `pride`, `realisation`, `remorse`, `sadness`, `surprise`, `trust`
- `participant_id`: matches the format in the users file (e.g. `participant_0`)
- `created_date`: timezone-aware timestamp with mixed UTC offsets (e.g. `2023-03-09 05:17:54+00:00`, `2023-04-20 04:24:13+01:00`); normalised to UTC after loading

### 2. Select a User and Their Timeline

```python
# Select a specific user by participant_id
target_id = users["participant_id"].iloc[0]  # or set any participant_id directly

# Get all tweets for that user, sorted chronologically
user_timeline = (
    timelines[timelines["participant_id"] == target_id]
    .sort_values("created_date")
)

print(f"Tweets for participant {target_id}:")
print(user_timeline[["participant_id", "created_date", "anonymised_text"]])
```

You can also filter users by condition label:

```python
# Using gold labels (string)
depressed_users = users[users["gold_depression"] == "depressed"]
anxious_users   = users[users["gold_anxiety"] == "anxious"]
comorbid_users  = users[(users["gold_depression"] == "depressed") & (users["gold_anxiety"] == "anxious")]

# Using binary labels
depressed_users = users[users["depression"] == 1]

# Get timelines for all depressed users
depressed_timelines = timelines[timelines["participant_id"].isin(depressed_users["participant_id"])]
```

### 3. Select a Specific Emotion from the Timeline

```python
# All 26 emotion columns
emotion_columns = [
    "admiration", "amusement", "anger", "annoyance", "anticipation",
    "approval", "confusion", "curiosity", "desire", "disapproval",
    "disgust", "disappointed", "excitement", "fear", "gratitude",
    "grief", "joy", "love", "nervousness", "optimism", "pride",
    "realisation", "remorse", "sadness", "surprise", "trust"
]

# Select a single emotion
emotion_data = timelines[["participant_id", "created_date", "sadness"]]
print(emotion_data.head())
```

Select multiple emotions at once:

```python
target_emotions = ["sadness", "fear", "grief"]
emotion_subset = timelines[["participant_id", "created_date"] + target_emotions]
print(emotion_subset.head())
```

Filter tweets where a specific emotion exceeds a threshold:

```python
# Tweets with high sadness intensity (emotion scores range from 0.0 to 1.0)
high_sadness = timelines[timelines["sadness"] > 0.5][["participant_id", "created_date", "sadness"]]
print(high_sadness)
```

Aggregate emotion intensity per user over their full timeline:

```python
# Mean emotion intensity per user across all their tweets
user_emotion_profile = (
    timelines.groupby("participant_id")[emotion_columns]
    .mean()
    .reset_index()
)

# Merge with user labels for downstream analysis
user_emotion_profile = user_emotion_profile.merge(
    users[["participant_id", "gold_depression", "gold_anxiety", "depression", "anxiety"]],
    on="participant_id"
)
print(user_emotion_profile.head())
```

---

## High-Agreement Subset

The agreement among the five emotion annotators is low across the full corpus. The high-agreement subset contains only the tweets on which the annotators largely agreed. It is intended for users who need higher-confidence emotion labels. The full corpus still keeps all annotations.

### How the subset was built

1. The fine-grained emotion labels of each annotator were mapped to Plutchik's eight basic emotions: `anger`, `anticipation`, `disgust`, `fear`, `joy`, `sadness`, `surprise`, `trust`. The `neutral` label was not mapped. An annotator who selected only `neutral` therefore assigned no emotion to the tweet.
2. For each tweet, the Jaccard similarity was calculated for every pair of the five annotators (ten pairs). It is the number of emotions selected by both annotators divided by the number of distinct emotions selected by either of them. If neither annotator selected an emotion, the pair scores 1.
3. The agreement score of a tweet is the average of its ten pairwise similarities.
4. A tweet was kept if all five annotators annotated it and its agreement score was at least 0.6.

The subset contains 913 tweets (14.2% of the corpus) from 103 participants. Of these participants, 42 are labelled as depressed and 23 as anxious. Krippendorff's alpha over the eight emotions rises from 0.163 on the full corpus to 0.582 on the subset.

| Agreement threshold | Tweets (%) | Krippendorff's alpha | Participants (depressed/anxious) |
|---|---|---|---|
| Full corpus | 6,420 (100.0) | 0.163 | 165 (60/34) |
| ≥ 0.4 | 1,795 (28.0) | 0.428 | 127 (49/26) |
| ≥ 0.5 | 1,061 (16.5) | 0.531 | 108 (44/23) |
| **≥ 0.6 (released)** | **913 (14.2)** | **0.582** | **103 (42/23)** |
| ≥ 0.7 | 414 (6.4) | 0.679 | 63 (22/12) |
| ≥ 0.8 | 370 (5.8) | 0.732 | 59 (22/11) |

### Two label variants

- **Majority vote** (`subset_majority_intensity.csv`): an emotion is assigned if at least three of the five annotators selected it.
- **Dawid-Skene** (`subset_dawidskene_intensity.csv`): emotions aggregated with the Dawid-Skene algorithm.

The two variants give identical labels for 97.4% of the tweets. The remaining 24 tweets differ by a single emotion, mostly `trust`. In 41 tweets no emotion is assigned, because four of the five annotators selected only `neutral`.

### Columns

Both files have the same columns: `participant_id`, `created_date`, `anonymised_text`, `agreement_score`, followed by the eight emotion columns.
- `participant_id`, `created_date`, `anonymised_text`: the same values as in `Dataset/timelines_all.csv` and `Dataset/users.csv`.
- `agreement_score`: the tweet's agreement score (0.6 to 1.0). Use it to select a stricter subset, for example `>= 0.7`.
- Emotion columns: the intensity of each assigned emotion, from 0.0 to 1.0. It is the highest manually annotated intensity among the fine-grained emotions that the Plutchik emotion covers. A value above `0.0` means the emotion is assigned. `0.0` means it is not assigned.

### Usage

```python
import pandas as pd

subset = pd.read_csv("Dataset/high_agreement_subset/subset_majority_intensity.csv", index_col=0)
users = pd.read_csv("Dataset/users.csv", index_col=0)

# Add the depression and anxiety labels of each participant
subset = subset.merge(users, on="participant_id")

# Select a stricter subset
strict = subset[subset["agreement_score"] >= 0.7]

# Binary labels: an emotion is assigned when its intensity is above zero
emotions = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust"]
labels = (subset[emotions] > 0).astype(int)
```

To link a subset tweet to the full timelines, match on `participant_id`, `created_date` and `anonymised_text` together. `participant_id` and `created_date` alone are not unique in the full corpus.

### Limitations

- The subset is more reliable than the full corpus, but its Krippendorff's alpha (0.582) is still below 0.67.
- Most tweets are labelled with `joy`, `anticipation` or `surprise`. `fear`, `trust` and `disgust` are rare. Agreement on `disgust` and `trust` remains close to zero, so use these two emotions with caution.
- Most participants have only a few tweets in the subset (a median of two). The subset suits tweet-level emotion analysis rather than user-level detection of depression and anxiety.

---

<!--
## Citation

If you use this dataset in your research, please cite:

```bibtex
@phdthesis{3f4692eaab864083970aeb2cf903fb57,
title = "Exploring Emotion Timeline Patterns in Social Media for Automatic Identification of Depression and Anxiety",
abstract = "Over the past years, public awareness of mental health issues has increased, and people are paying more attention to their mental well-being. Depressive and anxiety disorders are among the key causes of the global disease burden. These two mental conditions can disrupt the daily lives of people affected by them and, in severe cases, depression may even lead to suicide. To prevent suicide and alleviate the burden on the affected individuals, researchers have increasingly focused on automatically detecting these mental conditions using social media data, as people with mental health issues often seek supports and share their feelings on social media.Since depression and anxiety are chronic issues and related to emotions, past studies have utilised emotion information to identify social media users with depression and anxiety. However, these emotion features used in the past studies are often static, lacking the temporal fluctuation patterns that can effectively reflect the characteristics of these mental conditions. To address this issue, I propose a novel method that applies the timeline Shapelet classification method, a time series analysis method, to the automatic detection of depression and anxiety based on emotion intensity timeline patterns.This study involves two languages. I first created a new Thai dataset for depression and anxiety detection. Next, I selected and modified an existing English dataset for depression detection. Both datasets contain users' tweeting histories in X. Tweets in the Thai dataset were labelled with 26 emotion intensities by both human annotators and a Large Language Model (LLM). In contrast, tweets in the English dataset were automatically labelled with intensities of four emotions using an LLM. Based on the manually annotated Thai dataset, depression and anxiety are found to be associated with 14 and 10 emotions respectively. My study demonstrates that Shapelet classifiers can identify emotion intensity timeline patterns associated with depression and anxiety. Using these patterns, the classifiers detected depression with a precision of 0.7292 on the English dataset, and achieved maximum precision of 1.00 in detecting both depression and anxiety on the Thai dataset. These classifiers also outperformed benchmark models on the Thai dataset in detecting the two conditions, although they produced relatively low recall on both datasets. Finally, this study also investigates the potential of porting emotion intensity timeline patterns for cross-lingual depression detection, from English to Thai in this case. In my experiment, the Shapelet classifiers trained on English dataset could effectively detect depression in the Thai dataset, showing the potential of this approach for cross-lingual application, particularly for under-resourced languages.",
keywords = "Thai NLP, Emotion, Depression, Anxiety, Automatic detection, Social media, LLM, shapelets, Time series analysis, NLP",
author = "Ratchakrit Arreerard",
year = "2026",
doi = "10.17635/lancaster/thesis/3121",
language = "English",
publisher = "Lancaster University",
school = "Computing and Communications, Lancaster University",
}
```
--!>
