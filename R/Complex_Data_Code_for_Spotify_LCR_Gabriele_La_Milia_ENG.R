# SPOTIFY USER SEGMENTATION VIA LATENT CLASS REGRESSION (LCR)

library(poLCA)
library(dplyr)
library(tidyr)
library(readxl)
library(ggplot2)

# Load the dataset
spotify_data <- read_excel("Spotify_data.xlsx", sheet = "Sheet1")

# Rename variables and convert to factors
spotify <- spotify_data %>%
  mutate(
    Age_Group          = factor(Age),
    Gender             = factor(Gender),
    Usage_Period       = factor(spotify_usage_period),
    Listening_Device   = factor(spotify_listening_device),
    Subscription_Plan  = factor(spotify_subscription_plan),
    Premium_Willing    = factor(premium_sub_willingness),
    Preferred_Premium  = factor(preffered_premium_plan),
    Content_Preference = factor(preferred_listening_content),
    Music_Genre        = factor(fav_music_genre),
    Music_Time_Slot    = factor(music_time_slot),
    Music_Mood_Driver  = factor(music_Influencial_mood),
    Music_Frequency    = factor(music_lis_frequency),
    Music_Exploration  = factor(music_expl_method),
    Recommendation_Rec = factor(music_recc_rating),
    Podcast_Frequency  = factor(pod_lis_frequency),
    Podcast_Genre      = factor(fav_pod_genre),
    Podcast_Format     = factor(preffered_pod_format),
    Podcast_Host_Pref  = factor(pod_host_preference),
    Podcast_Duration   = factor(preffered_pod_duration),
    Podcast_Satisfact  = factor(pod_variety_satisfaction)
  ) %>%
  select(
    Age_Group, Gender, Usage_Period, Listening_Device, Subscription_Plan,
    Premium_Willing, Preferred_Premium, Content_Preference, Music_Genre, Music_Time_Slot,
    Music_Mood_Driver, Music_Frequency, Music_Exploration, Recommendation_Rec, Podcast_Frequency,
    Podcast_Genre, Podcast_Format, Podcast_Host_Pref, Podcast_Duration, Podcast_Satisfact
  ) %>%
  na.omit()

# The dataset contains user behavior data from the popular streaming platform Spotify.
# Specifically, it originates from a 2023 survey of 520 Indian users, publicly available on Kaggle.

# The survey consists of 20 items administered to Spotify users:
#
#  1) Age group
#  2) User gender
#  3) Tenure on the platform
#  4) Devices used to listen to Spotify
#  5) Current Spotify subscription plan
#  6) Willingness to subscribe to a Premium plan
#  7) Preferred Premium subscription tier (Individual, Family, Student)
#  8) Content preference (Music vs. Podcasts)
#  9) Favorite music genres
# 10) Preferred time slot for listening to music
# 11) Mood states influencing music selection
# 12) Listening contexts/situations (traveling, office, etc.)
# 13) Music discovery methods on Spotify
# 14) Rating of the platform's music recommendations
# 15) Podcast listening frequency
# 16) Favorite podcast genres
# 17) Preferred podcast format/structure (interview, storytelling, etc.)
# 18) Preference for celebrity vs. non-celebrity podcast hosts
# 19) Preference for short vs. long podcast episodes
# 20) Satisfaction with podcast variety


#### -- EXPLORATORY DATA ANALYSIS (EDA) --

# Gender breakdown across the 520 respondents:
ggplot(spotify, aes(x = Gender, fill = Gender)) +
  geom_bar(show.legend = FALSE) +
  geom_text(stat = 'count', aes(label = after_stat(count)), vjust = -0.5) +
  labs(
    title = "Gender Distribution",
    x = "Gender",
    y = "Number of Users"
  ) +
  theme_minimal()

# There are 391 Females, 114 Males, and 15 respondents in the "Others" category.

# Age distribution of respondents:
ggplot(spotify, aes(x = Age_Group, fill = Age_Group)) +
  geom_bar(show.legend = FALSE) +
  geom_text(stat = 'count', aes(label = after_stat(count)), vjust = -0.5) +
  labs(
    title = "Sample Age Distribution",
    x = "Age Group",
    y = "Number of Users"
  ) +
  theme_minimal()

# The most represented cohorts skew young, with a dominant share (422)
# in the 20-35 bracket and a substantial share (71) in the 12-20 bracket.

# Spotify subscription plan breakdown:
ggplot(spotify, aes(x = Subscription_Plan, fill = Subscription_Plan)) +
  geom_bar(show.legend = FALSE) +
  geom_text(stat = 'count', aes(label = after_stat(count)), vjust = -0.5) +
  labs(
    title = "Subscription Plan Distribution",
    x = "Subscription Type",
    y = "Number of Users"
  ) +
  theme_minimal()

# As expected, 424 respondents are on the Free plan and 96 hold a paid subscription.

# Conditional distribution by gender:
ggplot(spotify, aes(x = Subscription_Plan, fill = Gender)) +
  geom_bar(position = "fill") +
  labs(
    title = "Subscription Plan by Gender",
    x = "Subscription Type",
    y = "Proportion"
  ) +
  theme_minimal()

# Females show a slightly higher share on the Free plan than males,
# though the difference is modest.

# Content preference by age group:
ggplot(spotify, aes(x = Age_Group, fill = Content_Preference)) +
  geom_bar(position = "fill") +
  labs(
    title = "Content Preference by Age Group",
    x = "Age Group",
    y = "Proportion"
  ) +
  theme_minimal()

# In the 12-20 and 35-60 brackets, the gap between music and podcast preference is minimal.
# Notably, users aged 20-35 strongly favor music over podcasts on Spotify.
# The 6-12 and 60+ brackets have negligible sample sizes (3 and 1 observations, respectively).

# Music listening frequency conditioned on subscription plan:
ggplot(spotify, aes(x = Music_Frequency, fill = Music_Frequency)) +
  geom_bar(show.legend = FALSE) +
  facet_wrap(~ Subscription_Plan) +
  coord_flip() +
  theme_minimal()

# Too many response combinations due to multi-select (checkbox) formatting (35 levels),
# which would cause convergence instability in the EM algorithm. I therefore binarize
# into four macro-contexts: Traveling, Leisure, Focus, and Workout.

spotify <- spotify %>%
  mutate(
    Freq_Traveling = as.factor(ifelse(grepl("While Traveling", Music_Frequency), "Yes", "No")),
    Freq_Leisure   = as.factor(ifelse(grepl("leisure time", Music_Frequency), "Yes", "No")),
    Freq_Focus     = as.factor(ifelse(grepl("Office hours|Study Hours", Music_Frequency), "Yes", "No")),
    Freq_Workout   = as.factor(ifelse(grepl("Workout session", Music_Frequency), "Yes", "No"))
  )

# Drop the original column
spotify <- spotify %>%
  select(-Music_Frequency)

# Inspect unique values across all columns
lapply(spotify, unique)

# Apply the same dimensionality reduction to Music_Exploration (also derived from
# a multi-select checkbox), creating 4 binary indicators: Playlists, Recommendations,
# Radio, and Others:

spotify <- spotify %>%
  mutate(
    Explore_Playlists = ifelse(grepl("Playlists", Music_Exploration), "Yes", "No"),
    Explore_Recs      = ifelse(grepl("recommendations", Music_Exploration), "Yes", "No"),
    Explore_Radio     = ifelse(grepl("Radio", Music_Exploration), "Yes", "No"),
    Explore_Others    = ifelse(
      grepl("Others|Social media|Friends|Search", Music_Exploration),
      "Yes",
      "No"
    )
  ) %>%
  mutate(
    across(starts_with("Explore_"), as.factor)
  ) %>%
  select(-Music_Exploration)

# Now that listening contexts are binarized, inspect Yes/No counts
# across each context (Focus, Leisure, Traveling, Workout):

plot_data <- spotify %>%
  select(starts_with("Freq_")) %>%
  gather(key = "Context", value = "Response")

ggplot(plot_data, aes(x = Response, fill = Response)) +
  geom_bar() +
  facet_wrap(~ Context) +
  theme_minimal()

# Substantially more "No" than "Yes" responses for Focus (study/work) and Workout contexts.
# Substantially more "Yes" than "No" responses for listening while traveling.
# Roughly balanced Yes/No split for listening during leisure time.

# Podcast listening frequency conditioned on subscription plan:
ggplot(spotify, aes(x = Podcast_Frequency, fill = Podcast_Frequency)) +
  geom_bar(show.legend = FALSE) +
  facet_wrap(~ Subscription_Plan) +
  coord_flip() +
  theme_minimal()

# Free-tier users listen to podcasts rarely or never compared to Premium subscribers,
# among whom the distribution is much more balanced.

# Do users who discover music via Spotify's recommendation engine assign higher ratings to it?
# (Scores in Recommendation_Rec)
ggplot(spotify, aes(x = Explore_Recs, fill = Recommendation_Rec)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  labs(
    title = "Algorithm Satisfaction by Recommendation Usage",
    x = "Does the user discover music via Recommendations?",
    y = "Percentage Proportion",
    fill = "Recommendation Rating (1-5)"
  ) +
  theme_minimal()

# Yes, with pronounced skewness: users who rely on the recommendation algorithm rate it highly.

# Which devices do Premium subscribers use?
ggplot(spotify, aes(x = Listening_Device, fill = Subscription_Plan)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  coord_flip() +
  labs(
    title = "Premium Plan across Listening Devices",
    x = "Listening Device",
    y = "Proportion",
    fill = "Plan"
  ) +
  theme_minimal()

# Computer and Smart Speaker users are considerably more likely to hold a Premium plan
# than Smartphone-only users.

# In which age groups does Premium adoption predominate?
ggplot(spotify, aes(x = Age_Group, fill = Subscription_Plan)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  labs(
    title = "Free vs. Premium by Age Group",
    x = "Age Group",
    y = "Proportion",
    fill = "Plan"
  ) +
  theme_minimal()

# Excluding the 6-12 and 60+ brackets due to very small sample sizes, the 12-20 and 35-60
# cohorts exhibit higher Premium adoption rates than the 20-35 group.

# Check remaining high-cardinality variables
lapply(spotify, unique)

# Reduce cardinality for the remaining high-cardinality variables:
#  Listening_Device (15 levels)
#  Music_Mood_Driver (15 levels)
#  Podcast_Genre (20 levels)

# Listening_Device
spotify <- spotify %>%
  mutate(
    Device_Smartphone = factor(ifelse(grepl("Smartphone", Listening_Device), "Yes", "No")),
    Device_Computer   = factor(ifelse(grepl("Computer|laptop", Listening_Device), "Yes", "No")),
    Device_Speakers   = factor(ifelse(grepl("Smart speakers", Listening_Device), "Yes", "No"))
  ) %>%
  select(-Listening_Device)

# Music_Mood_Driver
spotify <- spotify %>%
  mutate(
    Mood_Relax     = factor(ifelse(grepl("Relaxation", Music_Mood_Driver), "Yes", "No")),
    Mood_Uplifting = factor(ifelse(grepl("Uplifting", Music_Mood_Driver), "Yes", "No")),
    Mood_Sadness   = factor(ifelse(grepl("Sadness", Music_Mood_Driver), "Yes", "No"))
  ) %>%
  select(-Music_Mood_Driver)

# Podcast_Genre
spotify <- spotify %>%
  mutate(
    Podcast_Genre = case_when(
      Podcast_Genre == "None" ~ "None",
      Podcast_Genre == "Comedy" ~ "Comedy",
      Podcast_Genre %in% c("Lifestyle and Health", "Health and Fitness") ~ "Health_Lifestyle",
      TRUE ~ "Others"
    ),
    Podcast_Genre = factor(Podcast_Genre)
  )

# The only remaining high-cardinality variable is Music_Genre (11 levels).
# Proceed with LCR estimation anyway; genres can be collapsed later if needed.


### -- LATENT CLASS REGRESSION (LCR) --

# Selected concomitant covariates: Age_Group, Gender, and Usage_Period.
# Concomitant covariates model the prior probability of latent class membership
# via multinomial logistic regression.

# Drop rows belonging to the 6-12 and 60+ age brackets due to sparse cell counts:
# 6-12: 3 observations
# 12-20: 71 observations
# 20-35: 422 observations
# 35-60: 23 observations
# 60+: 1 observation

spotify <- spotify %>%
  filter(!Age_Group %in% c("6-12", "60+"))

# Covariates that must remain factors (specify ordered levels for age)
age_order      <- c("12-20", "20-35", "35-60")
covariate_vars <- c("Age_Group", "Gender", "Usage_Period")

# Convert all manifest indicator columns to integer codes (1, 2, ...),
# keeping the three covariates as factors
spotify_model <- spotify %>%
  mutate(
    Age_Group    = factor(Age_Group, levels = age_order),
    Gender       = factor(Gender),
    Usage_Period = factor(Usage_Period),
    across(-all_of(covariate_vars), ~ as.integer(factor(.)))
  )

summary(spotify_model)

f_lcr_max <- cbind(
  Subscription_Plan, Premium_Willing, Preferred_Premium, Content_Preference,
  Music_Genre, Music_Time_Slot, Recommendation_Rec,
  Podcast_Frequency, Podcast_Genre, Podcast_Format, Podcast_Host_Pref, Podcast_Duration, Podcast_Satisfact,
  Freq_Traveling, Freq_Leisure, Freq_Focus, Freq_Workout,
  Explore_Playlists, Explore_Recs, Explore_Radio, Explore_Others,
  Device_Smartphone, Device_Computer, Device_Speakers,
  Mood_Relax, Mood_Uplifting, Mood_Sadness
) ~ Age_Group + Gender + Usage_Period

# FULL MODEL ESTIMATION WITH ALL MANIFEST INDICATORS

set.seed(123) # Ensure reproducibility of the EM algorithm

model_max <- poLCA(f_lcr_max,
                   data = spotify_model,
                   nclass = 2,
                   nrep = 30,      # 30 random starts to search for the global maximum likelihood
                   graphs = FALSE)

print(model_max)

# AIC and BIC are excessively high, with 400 estimated parameters/degrees of freedom
# relative to only ~520 observations. Feature selection is required to avoid
# severe over-parameterization penalties.


# Parsimonious model specification using domain-relevant manifest indicators:
# - Subscription_Plan separates Free from Premium users.
# - Content_Preference and Podcast_Frequency distinguish music vs. podcast consumption and intensity.
# - Freq_Traveling and Freq_Leisure capture situational listening contexts (commuting vs. leisure).

f_lcr_2 <- cbind(
  Content_Preference, Subscription_Plan, Podcast_Frequency,
  Freq_Traveling, Freq_Leisure
) ~ Age_Group + Gender + Usage_Period

# ==============================================================================
model_2 <- poLCA(f_lcr_2,
                 data = spotify_model,
                 nclass = 2,
                 nrep = 30,
                 graphs = FALSE)

print(model_2) # BIC: 3675.286


# Collapse Podcast_Frequency cardinality (from 5 levels down to 3):
# Fine-grained frequency distinctions are unnecessary here; three tiers suffice.
spotify <- spotify %>%
  mutate(Podcast_Frequency_New = case_when(
    Podcast_Frequency == "Never" ~ "Never",
    Podcast_Frequency == "Rarely" ~ "Rarely/Occasional",
    TRUE ~ "Regular_User" # Merges Daily, Once a week, and Several times a week
  ))

# Define concomitant covariates to remain as factors
covariate_vars <- c("Age_Group", "Gender", "Usage_Period")
age_order      <- c("12-20", "20-35", "35-60")

# Rebuild spotify_model by encoding all manifest indicators (including Podcast_Frequency_New)
# as integers while preserving factor covariates
spotify_model <- spotify %>%
  mutate(
    Age_Group    = factor(Age_Group, levels = age_order),
    Gender       = factor(Gender),
    Usage_Period = factor(Usage_Period),
    across(-all_of(covariate_vars), ~ as.integer(factor(.)))
  )

set.seed(123)

f_lcr_3 <- cbind(
  Content_Preference, Subscription_Plan, Podcast_Frequency_New,
  Freq_Traveling, Freq_Leisure
) ~ Age_Group + Gender + Usage_Period

model_3 <- poLCA(f_lcr_3,
                 data = spotify_model,
                 nclass = 3,
                 nrep = 30,
                 graphs = TRUE)

print(model_3) # BIC: 3350.667


# Perform a Grid Search from 2 to 6 latent classes and plot model selection criteria (AIC, BIC, ICL)
# GRID SEARCH: 2 TO 6 LATENT CLASSES

compute_icl <- function(model) {
  post_prob <- model$posterior
  post_prob[post_prob == 0] <- 1e-10
  entropy <- -sum(post_prob * log(post_prob))
  icl <- model$bic + (2 * entropy)
  return(icl)
}

# Initialize a data frame to store goodness-of-fit metrics
grid_results <- data.frame(
  Classes = 2:6,
  Log_Likelihood = NA,
  AIC = NA,
  BIC = NA,
  ICL = NA,
  Parameters = NA
)

# Run grid search loop
cat("Starting Grid Search from 2 to 6 classes...\n")

for (i in 1:nrow(grid_results)) {
  k <- grid_results$Classes[i]
  set.seed(123)
  
  # Fit poLCA with 30 random starts to avoid local maxima
  mod_k <- poLCA(f_lcr_3,
                 data = spotify_model,
                 nclass = k,
                 nrep = 30,
                 verbose = FALSE)
  
  # Store fit indices
  grid_results$Log_Likelihood[i] <- mod_k$llik
  grid_results$AIC[i]            <- mod_k$aic
  grid_results$BIC[i]            <- mod_k$bic
  grid_results$ICL[i]            <- compute_icl(mod_k) # <- Integrated Completed Likelihood (ICL)
  grid_results$Parameters[i]     <- mod_k$npar
  
  cat("Completed", k, "class model. BIC:", mod_k$bic, " | ICL:", grid_results$ICL[i], "\n")
}

# Print final summary table to console
cat("\n--- SUMMARY TABLE ---\n")
print(grid_results)

# ELBOW PLOT: AIC, BIC, AND ICL

# Reshape results to long format including ICL
grid_long <- grid_results %>%
  select(Classes, AIC, BIC, ICL) %>%
  pivot_longer(cols = c(AIC, BIC, ICL), names_to = "Metric", values_to = "Value")

# Plot information criteria across class counts
ggplot(grid_long, aes(x = Classes, y = Value, color = Metric, group = Metric)) +
  geom_line(size = 1) +
  geom_point(size = 3) +
  labs(
    title = "Comparison of Information Criteria (AIC vs. BIC vs. ICL)",
    x = "Number of Latent Classes",
    y = "Index Value"
  ) +
  theme_minimal() +
  scale_color_manual(values = c("AIC" = "#E69F00", "BIC" = "#0072B2", "ICL" = "#CC79A7"))

# Grid Search Conclusion:
# Classes  Log_Likelihood      AIC      BIC      ICL  Parameters
#       2       -1586.665 3213.330 3298.252 3436.529          20
#       3       -1569.150 3206.299 3350.667 3487.863          34

# While the 2-class BIC is slightly lower, the Log-Likelihood improves substantially
# from -1586.665 to -1569.150, indicating better empirical fit with a third class.
# Moreover, AIC reaches its global minimum at k = 3 (3206.299). Therefore, we proceed
# with analyzing the latent classes and concomitant coefficients at k = 3.


# --- Manifest Indicator Coding Legend ---
#
# Content_Preference:    1 = Music, 2 = Podcast
# Subscription_Plan:     1 = Free, 2 = Premium
# Podcast_Frequency_New: 1 = Never, 2 = Rarely/Occasional, 3 = Regular_User
# Freq_Traveling & Freq_Leisure: 1 = No, 2 = Yes


print(model_3)
# $Content_Preference
#           Pr(1)  Pr(2)
# class 1:  0.3622 0.6378
# class 2:  0.9594 0.0406
# class 3:  1.0000 0.0000
#
# $Subscription_Plan
#           Pr(1)  Pr(2)
# class 1:  0.6653 0.3347
# class 2:  0.8606 0.1394
# class 3:  0.9231 0.0769
#
# $Podcast_Frequency_New
#           Pr(1)  Pr(2)  Pr(3)
# class 1:      0 0.1764 0.8236
# class 2:      0 0.7421 0.2579
# class 3:      1 0.0000 0.0000
#
# $Freq_Traveling
#           Pr(1)  Pr(2)
# class 1:  0.3544 0.6456
# class 2:  0.3294 0.6706
# class 3:  0.4308 0.5692
#
# $Freq_Leisure
#           Pr(1)  Pr(2)
# class 1:  0.8428 0.1572
# class 2:  0.3488 0.6512
# class 3:  0.3308 0.6692


# ------ Interpretation of the 3-Class Solution ------

# Class 1: "Commuter Podcast Enthusiasts" (29.96% of population)
#
# Content_Preference: 63.78% exhibit a clear preference for Podcasts.
#
# Subscription_Plan: Highest concentration of paid subscribers across all segments (33.47% Premium).
#
# Podcast_Frequency_New: 82.36% are Regular Users.
#
# Freq_Traveling & Freq_Leisure:
#   Consumption is strongly tied to commuting/mobility (64.56% Yes), whereas the vast
#   majority do not listen during leisure time (84.28% No).


# Class 2: "Mainstream Spotify Users" (44.85% of population)
#
# Content_Preference: 95.94% listen almost exclusively to music.
#
# Subscription_Plan: Heavily concentrated in level 1 (ad-supported Free tier at 86.06%).
#
# Podcast_Frequency_New: Engage with podcasts only rarely/occasionally (74.21%).
#
# Freq_Traveling & Freq_Leisure: High engagement in both contexts (67.06% Yes for traveling;
#   65.12% Yes for leisure). For this segment, Spotify serves as a continuous, passive
#   background soundtrack during both transit and relaxation.


# Class 3: "Music Purists" (25.19% of population)
#
# Content_Preference: 100.00% exclusively prefer music.
#
# Subscription_Plan: 92.31% are Free-tier users.
#
# Podcast_Frequency_New: 100.00% report "Never" listening to podcasts.
#
# Freq_Traveling & Freq_Leisure: Balanced consumption across commuting (56.92% Yes)
#   and leisure time (66.92% Yes).


# Estimated class population shares (0.2996, 0.4485, 0.2519):
#   Prior latent class proportions estimated by the probabilistic model.
#
# Predicted class memberships (0.2946, 0.4535, 0.2519):
#   Empirical cluster proportions after modal assignment (hard clustering), assigning
#   each respondent to their highest posterior probability class.
#
# The modal assignment shares closely match the estimated population shares, indicating
# well-separated classes, negligible classification bias, and strong model stability.


# Extract Odds Ratios from multinomial logit coefficients
odds_ratio_table <- exp(model_3$coeff)
print("--- FINAL ODDS RATIOS (BASELINE COMPARISON) ---")
print(round(odds_ratio_table, 4))

# Reference Categories (Omitted Baselines):
# - Age: "12-20" (Teenagers)
# - Gender: "Female"
# - Tenure (Usage_Period): "More than 1 year"

# Class 1 (Commuter Podcast Enthusiasts) serves as the reference latent class.
# Column [,1] compares Class 2 (Mainstream Spotify Users) against Class 1.
# Column [,2] compares Class 3 (Music Purists) against Class 1.


# --- COLUMN [,1]: CLASS 2 (Mainstream Spotify Users) vs. CLASS 1 (Podcast Enthusiasts) ---
#   Age_Group20-35 (OR = 7.2355): Relative to teenagers (12-20), young adults have
#   7.2x higher odds of belonging to the mainstream music-focused segment.
#
#   Age_Group35-60 (OR = 0.4861): Adults aged 35-60 have ~51% lower odds than teenagers
#   of belonging to Class 2, confirming their closer alignment with Class 1.
#
#   GenderMale (OR = 0.9963): Negligible gender effect in this specific comparison.
#
#   Usage_PeriodMore than 2 years (OR = 9.1787): Long-tenured platform veterans exhibit
#   9.2x higher odds of favoring mainstream music over podcasts.


# --- COLUMN [,2]: CLASS 3 (Music Purists) vs. CLASS 1 (Podcast Enthusiasts) ---
#   Age_Group20-35 (OR = 6.8229): Confirms that the 20-35 cohort is the most averse
#   to podcasts compared to teenagers.
#
#   GenderMale (OR = 2.6655): Key finding. Males have 2.67x higher odds than females
#   of being strict Music Purists (Class 3) and avoiding podcasts altogether.
#
#   Usage_PeriodMore than 2 years (OR = 5.7109): Longer tenure (>2 years) drives users
#   to remain anchored in ad-supported, music-only consumption (Class 3).


# Concomitant Coefficient Analysis (Fit for 3 latent classes):
# Inspection of p-values reveals that behavioral and monetization segmentation is not
# driven solely by age, but exhibits a richer explanatory structure in which Gender and
# Usage_Period also play statistically significant roles.
#
# In the 2 vs. 1 comparison (Mainstream Users vs. Podcast Enthusiasts):
#   The Age_Group20-35 coefficient is highly significant (beta = 1.98, p = 0.005),
#   confirming young adults' strong inclination toward music relative to teenagers.
#   Conversely, the male gender effect vanishes completely (p = 0.994).
#   Instead, platform tenure (Usage_Period) becomes a primary driver: both newer users
#   (beta = 1.55, p = 0.028) and especially long-term veterans (beta = 2.22, p = 0.001)
#   show a statistically significant shift toward mainstream music consumption.
#
# In the critical 3 vs. 1 comparison (Music Purists vs. Podcast Enthusiasts):
#   We uncover the key finding: GenderMale becomes statistically significant
#   (beta = 0.98, p = 0.032). This refutes a purely generational explanation:
#   monetization patterns and podcast aversion have a clear gender dimension, with male
#   users significantly more likely to remain locked into music-only consumption (Class 3).
#   Within this equation, the 20-35 age bracket (p = 0.002), newer users (p = 0.044),
#   and long-term veterans (p = 0.005) also remain strong, statistically significant predictors.