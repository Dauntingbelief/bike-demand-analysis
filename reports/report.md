# What drives hourly bike-share demand, and how accurately can it be predicted?

## Abstract

This project analyses 17,379 hourly records from the Capital Bikeshare system in Washington, D.C., covering 2011 and 2012. Demand depends mainly on the hour and the type of day, then on season and weather. Registered users follow a commuting pattern, while casual users ride at weekends and in warm weather. Hours with rain or snow had about 41% less demand than clear hours, after allowing for month, day type and hour. For forecasts made 24 hours ahead, ridge regression was chosen by time-series cross-validation. On an unseen six-month test period its mean absolute error (MAE) was 48.2 rentals per hour, 25% below a seasonal baseline. Two tree-based models scored slightly better on the test period, so the choice of model was less certain than cross-validation suggested. The largest errors came on holidays and one week after unusual days. The scores assume an accurate weather forecast: with day-old weather, most of the benefit of weather data disappeared.

## 1. Introduction

A bike-share scheme fails its users when a station has no bikes, or no free docks. Forecasts of demand help operators decide when to move bikes and when to schedule maintenance. This report asks four questions:

1. How does demand vary by hour, season, weather and working day?
2. Do casual and registered users behave differently?
3. How well can hourly demand be predicted, and which features matter most?
4. When does the best model fail, and why?

Earlier work on the same system found that cold, rain and high humidity reduce bike-share use (Gebhart & Noland, 2014). This project adds a comparison of user types and a forecasting test that, apart from the weather, uses only information from at least 24 hours earlier.

## 2. Data

The data is the hourly file of the UCI Bike Sharing Dataset (Fanaee-T, 2013), introduced by Fanaee-T and Gama (2013). Each row gives one hour's rentals, split into casual and registered users, with calendar and weather information. The target is the total, `cnt`.

The file had no missing cells or duplicate timestamps, and the user counts always added up to the total. Other checks led to these decisions:

*Table 1. Data-quality issues and decisions.*

| Issue found | Decision | Reason |
|:---|:---|:---|
| 165 of 17,544 hours have no row | Not filled in as targets; counted as 0 inside lag features only | 98 fall between 02:00 and 05:59, and 72 fall on five days. No recorded count is 0, so absent rows probably mean no rentals |
| Humidity is 0% for all 22 rows on 10 March 2011 | Replaced with the median for the same hour that month | Physically impossible, so a sensor failure |
| Feels-like temperature is stuck for 24 hours on 17 August 2012 | Marked missing; variable not used in models | It largely duplicates temperature |
| Only 3 hours have heavy rain or snow | Merged with light rain or snow | Too few to analyse |
| 2,180 hours have zero wind speed | Kept | Consistent with calm air or a sensor threshold |

The documentation also contradicts itself. The Readme supplied with the data says to multiply temperature by 41, but the UCI web page gives a minimum-maximum formula (−8 to 39 °C) for the hourly file. The web page is right: its matching formula for feels-like temperature returns almost exact whole degrees, and the Readme's version would mean that Washington never froze in two years. The Readme also calls season 1 spring, although it runs from 21 December to 20 March. This report calls it winter, as the web page does.

## 3. Methodology

### 3.1 Hypothesis tests

Hourly demand is strongly autocorrelated: the correlation is 0.84 with the previous hour and 0.88 with the same hour a week earlier (Figure 1). Ordinary tests assume independent observations, so they overstate the evidence. Both tests were designed to avoid this.

![Autocorrelation of hourly demand](figures/07_autocorrelation.png)
*Figure 1. Raw demand repeats every day and every week. Dividing by the average for the same month, day type and hour removes most of the cycle, but neighbouring hours remain related.*

**Working days.** H0: within a week, the ratio of working-day to non-working-day demand is centred on 1. H1: it is not. Comparing days within the same week cancels out season and growth. This gives 104 weekly log-ratios with little remaining autocorrelation (between −0.11 and 0.09 at a lag of one week). Shapiro-Wilk tests rejected normality for total and registered demand, so a Wilcoxon signed-rank test was used, with Holm correction across three tests.

**Weather.** H0: relative demand has the same distribution in clear, misty and wet hours. H1: at least one differs. Relative demand is the count divided by the average for the same month, day type and hour, which allows for rain being more common at certain times. A Kruskal-Wallis statistic was compared with the values obtained by sliding the weather record along the demand record by 718 different numbers of days. Each slide keeps both series' autocorrelation but breaks the real link between them. Confidence intervals came from a bootstrap that resamples whole weeks, following the block principle of Künsch (1989).

### 3.2 Features and forecast horizon

Forecasts are made **24 hours ahead**. Four features use past demand: the same hour one day earlier, the same hour one week earlier, the same hour on the last day of the same type (so Monday is compared with Friday, not Sunday), and mean demand over a week. All are at least 24 hours old. `casual` and `registered` are never predictors because they sum to the target. An automated test corrupts all later demand and confirms that the features do not change.

Time of year, and hour in the linear model, are encoded as sine and cosine waves, so that 23:00 sits next to midnight. The linear model also receives interactions between hour and working day, because the daily shape differs, and between past demand and both rain and temperature, because weather is likely to change demand proportionally. Trees can find such interactions themselves, so they receive the raw hour.

### 3.3 Models and validation

Four models were compared: a seasonal naive baseline (demand at the same hour last week), ridge regression (Hoerl & Kennard, 1970), a random forest (Breiman, 2001) and gradient boosting (Friedman, 2001). All used scikit-learn (Pedregosa et al., 2011).

The data was split by date. Models were trained on 12,795 hours up to 29 June 2012 and tested on 4,376 hours from July to December 2012. Settings were tuned on the training period only, using five expanding `TimeSeriesSplit` folds with a 24-hour gap. Each model is therefore judged only on data later than its training data (Hyndman & Athanasopoulos, 2021). The model with the lowest cross-validated root mean squared error (RMSE) was fixed as the chosen model before the test set was scored, once.

## 4. Results

### 4.1 How does demand vary?

**Growth and season.** Mean demand rose from 144 rentals per hour in 2011 to 235 in 2012, an increase of 63% (Figure 2). Demand was highest in summer (236 per hour) and lowest in winter (111). Every season was busier in 2012 (Figure 3). Each season was observed only about twice, so seasonal differences are described here rather than tested.

![Daily rentals over two years](figures/01_daily_demand.png)
*Figure 2. Demand grew quickly on top of a yearly cycle. The shaded period was kept for testing.*

![Mean demand by season and year](figures/03_season_by_year.png)
*Figure 3. The seasonal pattern was similar in both years, at a higher level in 2012.*

**Hour and working day.** Working days have two sharp peaks, averaging 477 rentals at 08:00 and 525 at 17:00. Non-working days have one broad peak, reaching 373 at 13:00 (Figure 4). The effect of the hour therefore depends on the type of day.

![Mean demand by weekday and hour](figures/02_hour_by_weekday.png)
*Figure 4. Commuting peaks appear from Monday to Friday and vanish at weekends.*

The daily total hardly changes, however. It was an estimated 6.9% higher on working days, but the evidence was weak (Wilcoxon p = 0.104, matched rank-biserial correlation 0.18). The 95% bootstrap interval of 0.4% to 12.0% only just excludes zero, so the result is best called inconclusive. Treating all hours as independent would have given p = 0.006 and false confidence.

**Weather.** Weather was clearly associated with demand (Kruskal-Wallis H = 1,723, ε² = 0.10, shift-test p = 0.001, the smallest value this test can give). Compared with clear hours, relative demand was 41% lower in rain or snow (95% interval 37% to 46%) and 5% lower in mist or cloud (2% to 8%), as Figure 5 shows. Autocorrelation mattered here too: 5% of the shifted statistics exceeded 27.2, compared with a textbook threshold of 6.0. The conclusion survives because the effect is so large.

![Demand relative to normal by weather](figures/04_weather_effect.png)
*Figure 5. Rain or snow goes with a large drop in demand; mist makes little difference. Bars show 95% week-block bootstrap intervals.*

### 4.2 Do casual and registered users differ?

Yes, strongly. Registered users made 81% of rentals. Within the same week, their demand was 34% higher on working days (95% interval 29% to 39%), whereas casual demand was 56% lower (54% to 60%). Both results had Holm-adjusted p < 0.001 and rank-biserial correlations near their maximum (0.96 and −0.98). These opposite effects explain why total demand barely changes.

![Hourly profiles by user type](figures/06_user_profiles.png)
*Figure 6. Registered users create the commuting peaks. Casual users have a single gentle hump on every type of day, and it is much larger at weekends.*

Casual users were also more sensitive to temperature (Figure 7). On days averaging about 26 °C, casual rentals reached 157% of their own average, compared with 123% for registered users. On the coldest days they fell to 11% and 40%. Both groups rode less on the hottest days. This suggests mostly necessary trips by registered users and leisure trips by casual users, although trip purpose is not recorded.

![Daily rentals by temperature and user type](figures/05_temperature_by_user.png)
*Figure 7. Casual demand varies more steeply with temperature. Growth and season are not removed here.*

### 4.3 How well can demand be predicted?

*Table 2. Model comparison. Errors are in rentals per hour. CV is five-fold time-series cross-validation on the training period.*

| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
|:---|---:|---:|---:|---:|---:|---:|
| Seasonal naive | 52.1 | 89.2 | 0.717 | 64.3 | 110.6 | 0.747 |
| **Ridge regression (chosen)** | 40.7 | 62.8 | 0.860 | 48.2 | 74.6 | 0.885 |
| Random forest | 41.9 | 68.4 | 0.834 | 45.4 | 72.6 | 0.891 |
| Gradient boosting | 41.9 | 66.2 | 0.845 | 46.8 | 72.5 | 0.891 |

Ridge regression won cross-validation. On the test set it cut the baseline's MAE by 25% and its RMSE by 33%. Its MAE equals 19% of mean test demand (254 rentals per hour).

Both tree models, however, beat ridge on the test set. The random forest's MAE was lower by 2.9 (95% week-block interval 1.6 to 4.2). Gradient boosting was lower by 1.4, but that interval includes zero (−1.3 to 4.3). Ridge remains the chosen model, because switching now would mean using the test set for selection.

A likely reason is growth. Ridge's cross-validation advantage was largest in the first fold, when the models had seen only January to early April 2011 and had to predict spring and early summer. Trees cannot predict beyond the range they were trained on. By July 2012 the training data covered more than a full year, so this weakness mattered less.

**Which features matter?** Permutation importance measures how much the error rises when an input is shuffled. Past demand dominated: shuffling all four past-demand features raised MAE by 140, compared with 18 for calendar inputs and 16 for weather (Figure 8). Demand on the last similar day and demand one week earlier were the top two inputs in all three fitted models. Calendar inputs look modest because past demand already carries the daily pattern.

![Permutation importance for ridge regression](figures/08_importance.png)
*Figure 8. Permutation importance on the test set. Past-demand features overlap, so the grouped result is more reliable than the individual bars.*

Removing information and refitting agrees:

*Table 3. Effect of removing information from the chosen model.*

| Ridge version (cross-validated) | MAE | RMSE | R² |
|:---|---:|---:|---:|
| All features | 40.7 | 62.8 | 0.860 |
| Weather from 24 hours earlier | 51.6 | 77.6 | 0.786 |
| No weather | 52.6 | 79.0 | 0.778 |
| No past demand | 73.9 | 107.9 | 0.587 |

The main results use observed weather in place of a forecast. Using weather from 24 hours earlier, a very crude forecast, removes most of the benefit. With no weather, the model's MAE is no better than the baseline's 52.1, although its RMSE is lower.

### 4.4 When does the model fail?

**Busy hours.** MAE peaked at 105 rentals at 17:00, 102 at 18:00 and 94 at 08:00 (Figure 9). These are also the busiest hours, so the relative error there was 17% to 19%. The model also under-predicted at these times, by 49 rentals at 17:00.

**Rain and snow.** MAE was 79 in wet hours, compared with 46 in clear ones. That is 44% of mean demand, compared with 17%. A single "rain or snow" category cannot separate drizzle from a downpour.

**Late December.** Winter MAE was 65% of mean demand, but the test period contains only the last days of December. In cross-validation, which covers more of the winter, the figure was 26%. The test result says more about Christmas than about winter.

![Test error by hour, season and weather](figures/09_errors.png)
*Figure 9. Test MAE for ridge regression. Percentages show MAE relative to mean demand in that group. The test period contains no spring.*

**Unusual days, and the week after them.** Errors were concentrated: the worst 5% of hours produced 52% of the total squared error. Two of the ten worst days were the public holidays of 4 July and Thanksgiving, when the model predicted morning commuters who did not appear. Several others came one week *after* something unusual. On 6 November, a week after Hurricane Sandy, the model under-predicted by 96 rentals per hour. On 1 December, a week after Thanksgiving weekend, it under-predicted by 106. Both times it carried the previous week's low demand forward (Figure 10).

This was a general pattern. On the 40 test days when total demand differed by more than 30% from the same weekday a week earlier, average MAE was 64. On the 84 days when it differed by less than 10%, MAE was 42. Seven of the ten worst days were in the first group.

![Predicted and actual demand in three weeks](figures/10_forecast_weeks.png)
*Figure 10. The model follows an ordinary week well. A week after the storm, it under-predicts Monday and Tuesday because it echoes the disruption. Gaps are hours with no data.*

## 5. Discussion

The results fit together. Commuting makes demand regular, so last week's demand is a strong predictor. The same reliance explains the failures: a model that trusts last week repeats last week's exceptions. An obvious improvement would be to replace lags from holidays and storm days with a typical value.

The model comparison carries two lessons. A linear model with carefully chosen interactions performed nearly as well as the trees. Also, cross-validation on a fast-growing system can favour models that extrapolate, and that advantage may not last, so the choice should be re-checked regularly.

For operators, weekday peaks are driven by registered users, while weekend demand depends more on casual users, and so on temperature. The model tends to under-predict the evening peak, so some spare capacity would be sensible then.

All of these relationships are associations. Rainy hours had less demand, but wind, darkness or cancelled events may contribute.

## 6. Limitations

- **Observed weather replaces forecasts.** Real accuracy would probably fall between the first two rows of Table 3.
- **One test period.** It has no spring and only a few winter days, so scores for other seasons may differ.
- **Only two years, during rapid growth.** Season and growth cannot be fully separated, and the results may not apply to today's system or other cities.
- **Rentals are not demand.** Empty stations hide unmet demand, and the data has no station-level detail.
- **Missing hours are assumed to be zero in lags.** This cannot be confirmed.
- **The weather comparison is not perfect.** Temperature still varies within a month, so the rain effect may include some effect of cooler air.

## 7. Conclusion

1. **Variation.** Demand depends most clearly on the hour and type of day. It is highest in summer and lowest in winter, and is about 41% lower in rain or snow than in clear weather. There is no firm evidence that the daily total differs on working days.
2. **User types.** They differ sharply. Registered users ride more on working days and at commuting times. Casual users prefer weekends and warm days.
3. **Prediction.** Demand can be predicted 24 hours ahead with an MAE of 48.2 rentals per hour and an R² of 0.885, given accurate weather. Past demand matters most. The tree models were slightly more accurate on the test period.
4. **Failures.** The model struggles at rush hour, in wet weather, on holidays, and a week after unusual days, because it relies on last week being normal.

## References

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894

Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence, 2*(2–3), 113–127. https://doi.org/10.1007/s13748-013-0040-3

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

Gebhart, K., & Noland, R. B. (2014). The impact of weather conditions on bikeshare trips in Washington, DC. *Transportation, 41*(6), 1205–1225. https://doi.org/10.1007/s11116-014-9540-7

Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634

Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/

Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics, 17*(3), 1217–1241. https://doi.org/10.1214/aos/1176347265

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
