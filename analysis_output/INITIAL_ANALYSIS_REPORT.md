# Initial Analysis Report — MindPulse Pilot Sessions

Generated: 2026-06-09 14:36 UTC

## 1. Dataset inventory

- **Rows:** 43,289
- **Columns:** 66
- **Sessions:** 291
- **Participants:** 280
- **Cases:** 291
- **Median session length:** 149 rows (59.6 s)

## 2. Data quality

Columns with missing values:

                       missing_count  missing_pct
signal_quality_index           43289       100.00
activity_level                 43289       100.00
lag_hrv_3                        873         2.02
lag_emotion_valence_3            873         2.02
lag_emotion_valence_2            582         1.34
lag_hrv_2                        582         1.34
hrv_slope                        582         1.34
hrv_delta                        291         0.67
hr_delta                         291         0.67
focus_delta                      291         0.67
lag_hrv_1                        291         0.67
lag_emotion_valence_1            291         0.67

**Dropped from correlation (empty or constant):** signal_quality_index, activity_level, cognitive_readiness_encoded

## 3. Target imbalance (row level)

### `physical_state_label`

                      count    pct
physical_state_label              
Focused               41219  95.22
Stressed               2052   4.74
Recovery                 18   0.04

### `emotional_state_label`

                       count    pct
emotional_state_label              
Neutral                40077  92.58
Positive                2791   6.45
Negative                 421   0.97

### `stress_label`

              count    pct
stress_label              
low           41972  96.96
high           1266   2.92
elevated         51   0.12

## 4. Target imbalance (session level)

### `physical_state_label`

                      count    pct
physical_state_label              
Focused                 276  94.85
Stressed                 15   5.15

### `emotional_state_label`

                       count    pct
emotional_state_label              
Neutral                  276  94.85
Positive                  12   4.12
Negative                   3   1.03

### `stress_label`

              count    pct
stress_label              
low             282  96.91
high              9   3.09

## 5. Multicollinearity watchlist

Feature pairs with |Pearson| ≥ 0.85:

                  feature_a                   feature_b  correlation
           relative_time_ms                  time_index       1.0000
            emotion_neutral               arousal_proxy      -1.0000
                  hrv_delta                 focus_delta       0.9977
              emotion_happy      positive_emotion_score       0.9974
          sensor_confidence                 focus_index       0.9973
             heart_rate_bpm          hr_rolling_mean_3s       0.9960
autonomic_stability_encoded         mental_load_encoded      -0.9896
         hr_rolling_mean_3s     event_stress_onset_flag       0.9866
        hrv_rolling_mean_3s                   lag_hrv_3       0.9848
                focus_index       focus_rolling_mean_3s       0.9840
             heart_rate_bpm     event_stress_onset_flag       0.9838
          sensor_confidence       focus_rolling_mean_3s       0.9812
            emotion_entropy         emotion_variability      -0.9797
        hrv_rolling_mean_3s                   lag_hrv_2       0.9795
               hrv_rmssd_ms                   lag_hrv_1       0.9785
                  lag_hrv_1                   lag_hrv_2       0.9783
                  lag_hrv_2                   lag_hrv_3       0.9782
          emotion_intensity         emotion_variability       0.9781
              valence_score       lag_emotion_valence_1       0.9711
      lag_emotion_valence_1       lag_emotion_valence_2       0.9711
      lag_emotion_valence_2       lag_emotion_valence_3       0.9709
        hrv_rolling_mean_3s                   lag_hrv_1       0.9691
               hrv_rmssd_ms                   lag_hrv_2       0.9564
                  lag_hrv_1                   lag_hrv_3       0.9561
               hrv_rmssd_ms         hrv_rolling_mean_3s       0.9556
              valence_score       lag_emotion_valence_2       0.9408
      lag_emotion_valence_1       lag_emotion_valence_3       0.9406
               hrv_rmssd_ms autonomic_stability_encoded       0.9398
               emotion_fear            emotion_surprise       0.9368
               hrv_rmssd_ms                   lag_hrv_3       0.9338

## 6. Strongest row-level feature ↔ target associations (Spearman)

Ordinal maps: stress low=0/elevated=1/high=2; physical Recovery=0/Focused=1/Stressed=2; emotional Neutral=0/Positive=1/Negative=2.

### `stress`

target                     feature  pearson  spearman  abs_spearman
stress     event_stress_onset_flag   0.8913    0.8789        0.8789
stress              heart_rate_bpm   0.8851    0.8365        0.8365
stress          hr_rolling_mean_3s   0.8839    0.8365        0.8365
stress             calories_active   0.6069    0.8353        0.8353
stress autonomic_stability_encoded  -0.7738   -0.7627        0.7627
stress         mental_load_encoded   0.7686    0.7452        0.7452
stress           sensor_confidence  -0.8745   -0.5751        0.5751
stress                 focus_index  -0.8816   -0.5600        0.5600
stress                hrv_rmssd_ms  -0.7231   -0.5369        0.5369
stress                   lag_hrv_1  -0.7135   -0.5289        0.5289
stress                   lag_hrv_2  -0.7041   -0.5219        0.5219
stress                   lag_hrv_3  -0.6944   -0.5141        0.5141
stress     autonomic_state_encoded   0.4860    0.4793        0.4793
stress       focus_rolling_mean_3s  -0.8641   -0.4660        0.4660
stress         hrv_rolling_mean_3s  -0.6963   -0.4469        0.4469

### `physical`

  target                     feature  pearson  spearman  abs_spearman
physical autonomic_stability_encoded  -0.9954   -0.9958        0.9958
physical         mental_load_encoded   0.9806    0.9519        0.9519
physical           sensor_confidence  -0.8994   -0.7250        0.7250
physical                hrv_rmssd_ms  -0.9309   -0.7059        0.7059
physical                 focus_index  -0.9023   -0.7058        0.7058
physical                   lag_hrv_1  -0.9167   -0.6950        0.6950
physical     event_stress_onset_flag   0.6939    0.6942        0.6942
physical                   lag_hrv_2  -0.9023   -0.6839        0.6839
physical                   lag_hrv_3  -0.8877   -0.6728        0.6728
physical          hr_rolling_mean_3s   0.6837    0.6478        0.6478
physical              heart_rate_bpm   0.6818    0.6474        0.6474
physical             calories_active   0.4706    0.6468        0.6468
physical       focus_rolling_mean_3s  -0.8757   -0.5890        0.5890
physical         hrv_rolling_mean_3s  -0.8884   -0.5886        0.5886
physical             spo2_valid_flag  -0.4907   -0.4909        0.4909

### `emotional`

   target                  feature  pearson  spearman  abs_spearman
emotional dominant_emotion_encoded   0.9708    1.0000        1.0000
emotional          emotion_neutral  -0.6270   -0.4517        0.4517
emotional            arousal_proxy   0.6270    0.4517        0.4517
emotional             emotion_fear  -0.5283   -0.4200        0.4200
emotional          emotion_sadness  -0.3270   -0.4031        0.4031
emotional         emotion_surprise  -0.4769   -0.3898        0.3898
emotional            emotion_happy   0.5948    0.3377        0.3377
emotional   positive_emotion_score   0.5714    0.3348        0.3348
emotional    lag_emotion_valence_1   0.3468    0.3267        0.3267
emotional            valence_score   0.3542    0.3264        0.3264
emotional    lag_emotion_valence_2   0.3291    0.3200        0.3200
emotional    lag_emotion_valence_3   0.3141    0.3114        0.3114
emotional            emotion_anger   0.3902   -0.2922        0.2922
emotional   negative_emotion_score   0.0839   -0.2912        0.2912
emotional          emotion_entropy  -0.3337   -0.2565        0.2565

## 7. Session-level feature ↔ target associations (Spearman)

Aggregated per session (mean/std/min/max) to reduce temporal autocorrelation.

### `stress`

target                feature  pearson  spearman  abs_spearman
stress    heart_rate_bpm_mean   0.8689    0.8226        0.8226
stress     heart_rate_bpm_min   0.8732    0.8226        0.8226
stress     heart_rate_bpm_max   0.8115    0.8184        0.8184
stress        focus_index_min  -0.8674   -0.6959        0.6959
stress       hrv_rmssd_ms_min  -0.6955   -0.6808        0.6808
stress     heart_rate_bpm_std   0.0505    0.5852        0.5852
stress       hrv_rmssd_ms_max  -0.8720   -0.5729        0.5729
stress        focus_index_max  -0.8943   -0.5720        0.5720
stress      hrv_rmssd_ms_mean  -0.7623   -0.3963        0.3963
stress       focus_index_mean  -0.8817   -0.3963        0.3963
stress sensor_confidence_mean  -0.8742   -0.3957        0.3957
stress      spo2_percent_mean  -0.2764   -0.3348        0.3348
stress       spo2_percent_std   0.4481    0.2357        0.2357
stress       hrv_rmssd_ms_std   0.0592   -0.2184        0.2184
stress        focus_index_std   0.0811   -0.2164        0.2164

### `physical`

  target                feature  pearson  spearman  abs_spearman
physical        focus_index_min  -0.8933   -0.8910        0.8910
physical       hrv_rmssd_ms_min  -0.9076   -0.8884        0.8884
physical       hrv_rmssd_ms_max  -0.8114   -0.7326        0.7326
physical        focus_index_max  -0.7660   -0.7298        0.7298
physical    heart_rate_bpm_mean   0.6651    0.6284        0.6284
physical     heart_rate_bpm_min   0.6686    0.6284        0.6284
physical     heart_rate_bpm_max   0.6198    0.6251        0.6251
physical      hrv_rmssd_ms_mean  -0.9766   -0.5110        0.5110
physical       focus_index_mean  -0.8925   -0.5110        0.5110
physical sensor_confidence_mean  -0.8908   -0.5105        0.5105
physical      spo2_percent_mean  -0.6863   -0.4971        0.4971
physical     heart_rate_bpm_std   0.0330    0.4459        0.4459
physical       spo2_percent_std   0.7771    0.4173        0.4173
physical              age_first   0.2574    0.2085        0.2085
physical      valence_score_std   0.2196    0.2078        0.2078

### `emotional`

   target                     feature  pearson  spearman  abs_spearman
emotional            spo2_percent_std   0.1499    0.3512        0.3512
emotional           valence_score_std   0.4350    0.3034        0.3034
emotional           spo2_percent_mean  -0.1168    0.2354        0.2354
emotional            hrv_rmssd_ms_std   0.0803    0.2283        0.2283
emotional positive_emotion_score_mean   0.3970    0.2239        0.2239
emotional             focus_index_std   0.0737    0.2217        0.2217
emotional          valence_score_mean   0.1943    0.2185        0.2185
emotional negative_emotion_score_mean   0.1309   -0.2015        0.2015
emotional                   age_first   0.2383    0.1910        0.1910
emotional            hrv_rmssd_ms_min  -0.1486   -0.1348        0.1348
emotional             focus_index_min  -0.1593   -0.1300        0.1300
emotional      sensor_confidence_mean  -0.1413    0.1172        0.1172
emotional           hrv_rmssd_ms_mean  -0.1320    0.1167        0.1167
emotional            focus_index_mean  -0.1438    0.1154        0.1154
emotional          heart_rate_bpm_std   0.0018    0.0928        0.0928

## 8. Analyst notes for downstream ML

1. **Split by `session_id`** (or `case_id`) — never random row splits.
2. **Class imbalance** is severe for `stress_label=high` and `physical_state_label=Stressed`; use stratified session splits, class weights, or resampling.
3. **Temporal autocorrelation** inflates row-level correlations; prefer session aggregates or sequence models with proper grouping.
4. **Redundant features** (HRV lags, rolling means, deltas) will correlate highly — consider PCA, regularization, or feature selection.
5. **Primary stress signal** in this cohort: low `hrv_rmssd_ms`, low `focus_index`, high `heart_rate_bpm`, `mental_load_encoded`, `autonomic_state_encoded`.
6. **Emotion features** are mostly neutral-dominant; emotion targets have limited positive/negative examples.

## 9. Artifacts

- `correlation_pearson.csv`, `correlation_spearman.csv`
- `high_correlation_pairs.csv`
- `target_correlations_row.csv`, `target_correlations_session.csv`
- `numeric_summary.csv`, `session_summary.csv`, `missing_profile.csv`
- PNG plots in this folder
