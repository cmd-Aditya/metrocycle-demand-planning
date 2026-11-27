# MetroCycle Operations Planning: Demand Forecasting Project

**Author:** Aditya Mestry

## Project Overview
This repository contains a 7-day data analytics sprint forecasting daily bike-share demand for MetroCycle Operations. Using the UCI Capital Bikeshare dataset (2011-2012), we built a leakage-free Moving Average baseline to project demand for Jan 1–14, 2013, and translated those predictions into operational Coverage Units.

## Folder Guide
- **Source Data/**: Original, untouched CSV files.
- **Working Files/**: Python scripts (01–09) and cleaned intermediate data.
- **Forecasts/**: Output CSVs containing predictions, evaluation metrics, and the 14-day capacity plan.
- **Evidence/**: Audit logs and all high-resolution charts used in the report.
- **Report/**: The final 11-section written report (Word & PDF).
- **Presentation/**: The 8-slide executive presentation (PPTX & PDF).
- **Source Notes.docx**: The data audit trail, including the critical date-format fix.

## Key Results
- **Winning Model:** 7-Day Moving Average (MA7)
- **Validation Accuracy:** 10.51% WAPE
- **Holdout Accuracy:** 18.19% WAPE (Impacted by Hurricane Sandy anomaly)
- **Peak Staffing Requirement:** 9 Coverage Units / day (Base Scenario)

## How to Replicate
1. Run `01_data_audit.py` and `02_fix_dtypes.py` to clean the data.
2. Run `03_split_and_baselines.py` and `04_evaluation.py` to build and evaluate the model.
3. Run `05_projections_and_capacity.py` to generate the 14-day plan.
