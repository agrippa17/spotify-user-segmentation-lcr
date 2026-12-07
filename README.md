# Probabilistic User Segmentation on Spotify via Latent Class Regression (LCR)

![R](https://img.shields.io/badge/Language-R-276DC3?style=flat&logo=r&logoColor=white)
![Statistics](https://img.shields.io/badge/Methodology-Latent%20Class%20Regression-8A2BE2?style=flat)
![Package](https://img.shields.io/badge/Package-poLCA-success?style=flat)

## Why This Project Stands Out (Beyond Standard ML Clustering)
Most customer segmentation projects rely on distance-based algorithms (e.g., K-Means or Hierarchical Clustering), which struggle with survey data due to arbitrary Euclidean metrics on categorical variables and lack an inferential framework to explain *why* users belong to a specific group.

This project implements a **Latent Class Regression (LCR)** model in R (`poLCA`). By combining **soft probabilistic clustering** via the Expectation-Maximization (EM) algorithm with a **simultaneous multinomial logistic regression**, this framework:
1. Handles purely qualitative and multi-response survey variables natively without geometric distortion.
2. Models cluster membership probabilities as a function of demographic and behavioral covariates, yielding interpretable **Odds Ratios (OR)** and statistical significance ($p$-values).

---

## Dataset & Feature Engineering
* **Source:** [Spotify User Behavior Dataset (Kaggle)](https://www.kaggle.com/datasets/meeraajayakumar/spotify-user-behavior-dataset) — 520 survey responses across 20 behavioral and demographic questions.
* **Solving EM Convergence & Parameter Explosion:** 
  * Multiple-response ("checkbox") variables with up to 35 levels (e.g., `Music_Frequency`, `Music_Exploration`, `Listening_Device`) were decomposed into logical binary macro-families using Regular Expressions (`grepl`).
  * Sparse age brackets (`6-12` and `60+`, totaling 4 observations) were pruned to prevent singular matrices and numerical instability.
  * Parsimonious variable selection reduced the parameter space from 400 degrees of freedom (maximal model) to 34 estimated parameters across 5 high-signal manifest variables.

---

## Model Selection & Latent Segments ($K = 3$)
A Grid Search across $K \in \{2, \dots, 6\}$ latent classes (`nrep = 30` random restarts to avoid local maxima) was evaluated using **Log-Likelihood, AIC, BIC, and ICL** (Integrated Completed Likelihood):

| Classes ($K$) | Log-Likelihood | AIC | BIC | ICL | Parameters ($N_{par}$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | -1586.67 | 3213.33 | 3298.25 | 3436.53 | 20 |
| **3 (Selected)** | **-1569.15** | **3206.30** | **3350.67** | **3487.86** | **34** |
| 4 | -1560.83 | 3217.65 | 3421.57 | 3583.92 | 48 |

![Elbow Plot](figures/elbow_plot_criteria.png)

### Identified Behavioral Personas
1. **Class 1 — "Podcast Lovers on the Go" (29.96%):** Strong spoken-word orientation (63.78% prefer podcasts; 82.36% regular listeners), primarily consumed while commuting (`Freq_Traveling` = 64.56%). **Highest monetization tier (33.47% Premium).**
2. **Class 2 — "Mainstream Spotify Users" (44.85%):** Passive background music listeners (95.94% music preference) active across both commuting and leisure time. Heavily skewed toward the **Free tier (86.06%)**.
3. **Class 3 — "Music Purists" (25.19%):** Total rejection of spoken-word content (`Never` = 100%). Exclusively music-focused and almost entirely non-paying (**92.31% Free**).

![poLCA Conditional Probabilities](figures/polca_latent_classes.png)

---

## Covariate Effects & Odds Ratios (Multinomial Logit)
Using **Class 1 (Podcast Lovers)** as the reference baseline, exponentiating the regression coefficients ($\exp(\beta)$) reveals the structural drivers of cluster membership:

| Covariate (Baseline) | Class 2 vs. Class 1 (OR) | Class 3 vs. Class 1 (OR) | Key Statistical Insight |
| :--- | :---: | :---: | :--- |
| **Age: 20–35** *(vs. 12–20)* | **7.24** ($p=0.005$) | **6.82** ($p=0.002$) | Young adults have ~7x higher odds of falling into pure-music segments. |
| **Gender: Male** *(vs. Female)* | 1.00 ($p=0.994$) | **2.67** ($p=0.032$) | Men have 2.67x higher odds of completely rejecting podcasts. |
| **Tenure: > 2 Years** *(vs. 1–2 yrs)* | **9.18** ($p=0.001$) | **5.71** ($p=0.005$) | Long-term users remain entrenched in legacy Free music habits. |

---

## Actionable Business Recommendations
* **Monetization via Spoken-Word Content:** Podcasts act as the strongest conversion lever for Paid subscriptions (33.47% Premium share in Class 1). Promoting offline podcast downloads to 20–35 commuters can unlock high-value conversions.
* **Overcoming Male Podcast Resistance:** Since male users exhibit a statistically significant aversion to podcasts ($\text{OR} = 2.67$), recommendation engines should introduce spoken-word formats gradually through top-performing genres like *Comedy* or music-adjacent talk shows.

---

## Project Documentation
* 📄 **[Full Technical Report (PDF)](docs/Complex_Data_Report_La_Milia_Gabriele-ENG.pdf)** — Complete methodology, preprocessing code snippets, diagnostic tables, and statistical derivations.
* 📊 **[Executive Presentation (PDF)](docs/Presentation_LCR_La_Milia_Gabriele-ENG.pdf)** — Slide deck summarizing the workflow, visual diagnostics, and strategic takeaways.

---

## How to Run
1. Download `Spotify_data.xlsx` from [Kaggle](https://www.kaggle.com/datasets/meeraajayakumar/spotify-user-behavior-dataset) and place it inside the `data/` folder.
2. Install required R packages: `install.packages(c("tidyverse", "readxl", "poLCA", "ggplot2"))`.
3. Run the scripts sequentially from `R/01_data_cleaning.R` to `R/03_lcr_modeling.R`.