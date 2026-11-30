# Predicting Student Dropout with Logistic Regression

Can we identify university students at risk of dropping out early? I analysed data on **3,630 students** from a Portuguese higher education institution and built logistic regression models using information known at enrolment and after the first semester.

**Main result:** The full model correctly classifies **89.1%** of students it has not seen and finds **81% of the real dropouts** (recall 0.81). Good first-semester results and paying tuition on time strongly lower the risk; older age at enrolment and debt raise it.

---

## Question
Can we predict whether a university student will drop out, using only information that is available at enrolment and after the first semester, early enough for the university to help? Which factors are linked to a higher or lower risk?

---

## Data
- **Source:** [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697), UCI Machine Learning Repository (Polytechnic Institute of Portalegre, Portugal). Licence: CC BY 4.0.
- **One row** is one student.
- **Size:** 4,424 students and 37 columns (36 characteristics + the final outcome: *Dropout*, *Graduate* or *Enrolled*).
- **Used for modelling:** 3,630 students. The 794 *Enrolled* students were removed because their final outcome is not known yet. Of the rest, 2,209 graduated (61%) and 1,421 dropped out (39%).
- **Features (14, which become 30 columns after dummy coding):** age at enrolment, admission grade, previous qualification grade, number of first-semester units (courses) passed and their average grade, unemployment rate, gender, scholarship, debtor, tuition fees up to date, displaced student, daytime/evening attendance, marital status and course.
- **Dataset:** [`data.csv`](data.csv) in this repository (the original UCI file).

---

## Method
- **Logistic regression**, because the outcome is yes/no (dropout or not) and the model's coefficients can be read as **odds ratios**, which makes the results easy to explain to a university.
- **Second-semester results were left out on purpose:** they almost repeat the first semester (correlation 0.92) and come too late for early help.
- **70/30 stratified train/test split**, so that both sets have the same share of dropouts. Features were standardised using the training set only.
- **Recall** (the share of real dropouts the model finds) is the main metric, because missing a student who needs help is more costly than a false alarm.
- I compared a simple model (2 features) with the full model (30 features) and tested three regularisation strengths (C = 0.01, 1, 100).

---

## Results

| Model | Features | Test accuracy | Test recall | Missed dropouts |
| :--- | :---: | :---: | :---: | :---: |
| Simple model (age + first-semester passed units) | 2 | 0.838 | — | — |
| Full model, strong regularisation (C = 0.01) | 30 | 0.882 | 0.779 | 94 |
| **Full model (C = 1)** | 30 | **0.891** | **0.812** | **80** |
| Full model, weak regularisation (C = 100) | 30 | 0.892 | 0.815 | 79 |

On the test set (1,089 students), the full model found 346 of 426 real dropouts and raised only 39 false alarms among 663 graduates (precision 0.90, specificity 0.94).

### Key plot

![Factors linked to dropout](fig3_odds_ratios.png)

*The 10 strongest factors in the full model. An odds ratio below 1 (green) means lower risk of dropping out, above 1 (red) means higher risk, for an increase of one standard deviation in the feature.*

### Key findings
- **First-semester performance is the strongest signal.** One standard deviation more passed units (about 3 units) lowers the odds of dropping out about 4 times (odds ratio 0.24).
- **Money matters.** Students whose tuition fees are up to date have about 94% lower odds of dropping out; debtors have about 3 times higher odds.
- **Age and gender.** Older students at enrolment have higher risk. Men drop out more often than women (56% vs 30%), but after taking grades and payments into account the gap becomes smaller (odds ratio 2.95 without other features vs 1.87 in the full model).
- These are associations, not causes.

Other plots: [`fig1_class_balance.png`](fig1_class_balance.png), [`fig2_confusion_matrix.png`](fig2_confusion_matrix.png).

---

## What I Learned
That the choice of metric depends on the real problem: accuracy alone hides how many at-risk students are missed, so recall was more important here. I also learned to read logistic regression coefficients as odds ratios and to explain them in plain words.

---

## Repository Structure

```
student-dropout-prediction/
├── README.md
├── student_dropout_analysis.ipynb   # full analysis with explanations
├── data.csv                         # UCI dataset (semicolon-separated)
├── fig1_class_balance.png
├── fig2_confusion_matrix.png
├── fig3_odds_ratios.png
└── HW2_Belgibek_Dana.pdf            # written report
```

## How to Run

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook student_dropout_analysis.ipynb
```

---

Developed for **SDS 307 Modern Regression Analysis** at SDU University. **Author:** Dana Belgibek.
