# Reproduce the brightness perception EZ-DDM workflow using bmm
#
# Data from:
# Ratcliff & Rouder (1998), Experiment 1, participant N.H.
# Original example:
# Chavez & Vandekerckhove (2025)

# Goal:
# 1. Load and clean the brightness perception data
# 2. Compute EZ-DDM summary statistics by condition
# 3. Fit a 3-parameter EZ Diffusion model using bmm
# 4. Inspect posterior estimates

# -------------------------------------------------------------------------
# 0. Packages
# -------------------------------------------------------------------------

library(here)
library(bmm)
library(brms)
library(cmdstanr)
library(posterior)
library(bayesplot)

# Use cmdstanr as the Stan backend
options(brms.backend = "cmdstanr")

set.seed(15)

# -------------------------------------------------------------------------
# 1. Load data
# -------------------------------------------------------------------------

data_raw <- read.csv(
  here("sample-data", "nh.tsv"),
  sep = "",
  header = FALSE
)

colnames(data_raw) <- c("index", "cond", "response", "RT")

head(data_raw)
nrow(data_raw)

# -------------------------------------------------------------------------
# 2. Clean data
# -------------------------------------------------------------------------

data <- data_raw

# Recode response as accuracy.
#
# Conditions:
# 1-16:   majority black, accuracy instructions
# 18-33:  majority white, accuracy instructions
# 34-49:  majority black, speed instructions
# 51-66:  majority white, speed instructions
#
# Cells 17 and 50 are 50/50 black/white and will be removed later.

accuracy <- as.integer(
  data_raw$cond > 0  & data_raw$cond < 17 & data_raw$response == 1 |
  data_raw$cond > 17 & data_raw$cond < 34 & data_raw$response == 2 |
  data_raw$cond > 33 & data_raw$cond < 50 & data_raw$response == 1 |
  data_raw$cond > 50 & data_raw$cond < 67 & data_raw$response == 2
)

data$response <- accuracy

# Remove very slow responses, following the original example
data <- data[data$RT <= 3000, ]

# -------------------------------------------------------------------------
# 3. Compute EZ-DDM summary statistics
# -------------------------------------------------------------------------

ez_summaries <- function(subset) {
  
  cond <- unique(subset$cond)
  
  data.frame(
    cond     = cond,
    n_trials = nrow(subset),
    n_upper  = sum(subset$response),
    mean_rt  = mean(subset$RT / 1000),
    var_rt   = var(subset$RT / 1000),
    
    # Instruction predictor:
    # accuracy instructions = -0.5
    # speed instructions    =  0.5
    Xi = as.integer(cond > 33) - 0.5,
    
    # Stimulus configuration:
    # 0 corresponds to 50/50 black/white
    Xs = ((cond - 1) %% 33 - 16) / 5
  )
}

df <- do.call(
  rbind,
  lapply(sort(unique(data$cond)), function(i) {
    ez_summaries(data[data$cond == i, ])
  })
)

# Remove ambiguous 50/50 conditions
df <- df[df$Xs != 0, ]

# Add useful derived variables
df$acc_rate <- df$n_upper / df$n_trials
df$abs_Xs   <- abs(df$Xs)

head(df)
summary(df)

# -------------------------------------------------------------------------
# 4. Define the bmm EZ Diffusion model
# -------------------------------------------------------------------------

# The 3-parameter EZDM estimates:
# drift rate
# boundary separation
# non decision time
#
# It fixes the relative starting point to 0.5.

model_ez <- ezdm(
  mean_rt  = "mean_rt",
  var_rt   = "var_rt",
  n_upper  = "n_upper",
  n_trials = "n_trials",
  version  = "3par"
)

# -------------------------------------------------------------------------
# 5. Specify the regression structure
# -------------------------------------------------------------------------

# This is a simple bmm translation of the original idea:
#
# drift depends on stimulus strength, instruction, and their interaction
# bound depends on instruction
# ndt is estimated as an intercept only
#
# This is not the exact nonlinear metaregression from Chavez & Vandekerckhove (2025)
# but it is a clean first bmm implementation of the same idea.

formula_ez <- bmf(
  drift ~ 1 + Xi * abs_Xs,
  bound ~ 1 + Xi,
  ndt   ~ 1
)

# -------------------------------------------------------------------------
# 6. Fit the model
# -------------------------------------------------------------------------

fit_ez <- bmm(
  formula = formula_ez,
  data    = df,
  model   = model_ez,
  backend = "cmdstanr",
  chains  = 4,
  cores   = 4,
  iter    = 2000,
  warmup  = 1000,
  seed    = 15
)

# -------------------------------------------------------------------------
# 7. Inspect results
# -------------------------------------------------------------------------

summary(fit_ez)

# Population-level effects
brms::fixef(fit_ez)

# Check convergence diagnostics
brms::rhat(fit_ez)

# Posterior draws
draws <- posterior::as_draws_df(fit_ez)

head(draws)

# -------------------------------------------------------------------------
# 8. Posterior predictive check
# -------------------------------------------------------------------------

brms::pp_check(fit_ez)

# -------------------------------------------------------------------------
# 9. Save fitted model
# -------------------------------------------------------------------------

dir.create(here("output"), showWarnings = FALSE)

save(
  fit_ez,
  file = here("output", "brightness_ezdm_bmm_fit.RData")
)

