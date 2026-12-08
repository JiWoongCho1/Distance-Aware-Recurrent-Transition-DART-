# DART: Distance-Aware Recurrent Transition Module

DART is a gate modulation module for recurrent neural networks, developed for the early prediction of shock and in-ICU mortality using electronic health record (EHR) time series.

## Overview

DART explicitly compares the current input representation with historical hidden states and uses the resulting distance information to adjust recurrent memory updates.

The module consists of three main components:

- **History buffer:** stores a fixed number of recent hidden states.
- **Temporally weighted distance:** compares current and historical representations, assigning greater weight to recent states.
- **Gate modulation:** converts the aggregated distance into a learned gain that adjusts the contribution of new information.

DART was evaluated with LSTM, GRU, and xLSTM.

## Prediction Tasks

The study evaluates two early prediction tasks:

- **Shock prediction:** prediction of shock onset using a four-hour prediction horizon.
- **Mortality prediction:** prediction of in-ICU mortality using a four-hour prediction horizon.

For mortality prediction, the last recorded MAP or heart rate timestamp is used as a proxy for the event time.

Performance is evaluated in the overall cohort, short-stay admissions, long-stay admissions, and the 12-hour pre-event period.

## Dataset

The experiments use **HiRID**, a high-resolution ICU dataset available through PhysioNet:

https://physionet.org/content/hirid/1.1.1/

Access must be obtained directly through PhysioNet in accordance with its access requirements and data use agreement.

Patient-level data, including raw and processed HiRID records, are not distributed with this repository.
