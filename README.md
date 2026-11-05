![GitHub License](https://img.shields.io/github/license/views-platform/views-stepshifter)
![GitHub branch check runs](https://img.shields.io/github/check-runs/views-platform/views-stepshifter/main)
![GitHub Issues or Pull Requests](https://img.shields.io/github/issues/views-platform/views-stepshifter)
![GitHub Release](https://img.shields.io/github/v/release/views-platform/views-stepshifter)


<div style="width: 100%; max-width: 1500px; height: 400px; overflow: hidden; position: relative;">
  <img src="https://github.com/user-attachments/assets/1ec9e217-508d-4b10-a41a-08dface269c7" alt="VIEWS Twitter Header" style="position: absolute; top: -50px; width: 100%; height: auto;">
</div>


# **SK-Distributional**: Stepwise Forecasting with Uncertainty

> **Part of the [VIEWS Platform](https://github.com/views-platform) ecosystem for large-scale conflict forecasting.**

---

## 📚 Table of Contents  

1. [Overview](#overview)  
2. [Role in the VIEWS Pipeline](#role-in-the-views-pipeline)  
3. [Features](#features)  
4. [Installation](#installation)  
5. [Usage](#usage)  
6. [Architecture](#architecture)  
7. [Project Structure](#project-structure)  
8. [Contributing](#contributing)  
9. [License](#license)  
10. [Acknowledgements](#acknowledgements)  

---

## 🧠 Overview  
**views-skstepshifter** is a machine learning model designed for natively **distributional forecasting** using SK-like Models. 
It solves **[regression and classification]** tasks for time-series forcasting using a step-wise approach. 

**Key Capabilities**:
- **Probabilistic Outputs**: Nat.       
- **Learning Approach**:    
1. ```LinearRegressionModel```, 
2. ```RandomForest```, 
3. ```LightGBMModel```, 
4. ```XGBModel```,
5. ```HurdleModel```.  
- **Integration-Ready**: Built to seamlessly integrate into the larger **VIEWS Pipeline**. 


---

## 🌍 Role in the VIEWS Pipeline  

**Stepshifter** serves as part of the **Violence & Impacts Early Warning System (VIEWS)** pipeline. It complements the following repositories:  

- **[views-pipeline-core](https://github.com/views-platform/views-pipeline-core):** For data ingestion and preprocessing.  
- **[views-models](https://github.com/views-platform/views-models):** Handles training, testing, and deployment.  
- **[views-evaluation](https://github.com/views-platform/views-evaluation):** Evaluates and calibrates model outputs.  
- **[docs](https://github.com/views-platform/docs):** Organization/pipeline level documentation.


### Integration Workflow  

**Stepshifter** fits into the pipeline as follows:  
1. **Data Input:** Processes preprocessed data from [**views-pipeline-core**](https://github.com/views-platform/views-pipeline-core).  
2. **Model Execution:** This modeling approach involves shifting all independent variables in time, in order to train models that can predict future values of the dependent variable. 
3. **Post-Processing:** Outputs are sent to [**views-evaluation**](https://github.com/views-platform/views-evaluation) for further analysis.

---
