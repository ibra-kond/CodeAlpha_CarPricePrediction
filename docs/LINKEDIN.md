# LinkedIn material

## Post

I built a used vehicle price estimator for my Data Science internship at @CodeAlpha, and the simplest model won.

I compared 9 approaches on about 300 listings, from linear regression to random forests and gradient boosting. None beat a one-parameter depreciation rule by a clear margin, so I kept the rule: a vehicle loses about 11% of its value per year.

On 60 vehicles the model had never seen:
• average error of 0.573 lakh INR, against 3.564 when always guessing the median price
• 87% of real prices inside the 80% price range

What I took away:
• write the selection rule before looking at the scores
• remove duplicates before splitting, or the test leaks
• give a range, not just a number

It comes with a FastAPI service, a Streamlit app, tests, Docker files and a drift report. The data is small and old, so this is a learning project, not a pricing tool.

Code: https://github.com/ibra-kond/CodeAlpha_CarPricePrediction

#CodeAlpha #DataScience #MachineLearning #Python

## Video script (about 2 min 30 s)

| Time | On screen | What to say |
|---|---|---|
| 0:00 - 0:20 | Application title | "At what price should you sell a used car? This is my CodeAlpha project: a price, and an honest range around it." |
| 0:20 - 1:00 | Prediction tab: change the year, then the price when new | "I enter the vehicle. The app gives an estimate, an 80% range, and what drives it. If I enter a value the model has never seen, it warns me." |
| 1:00 - 1:15 | Batch CSV tab | "I can also price a whole file. Rows with a mistake are explained, not dropped." |
| 1:15 - 1:55 | Model & limits tab, comparison chart | "I compared nine models with repeated cross-validation. My rule was set in advance: a complex model must win by more than one standard deviation. None did, so I kept a one-parameter depreciation rule." |
| 1:55 - 2:15 | Test predictions chart | "On 60 unseen vehicles, the average error is 0.57 lakh, against 3.56 for a naive guess. The 80% range contained 87% of real prices." |
| 2:15 - 2:30 | Limits section | "The limit: about 300 old listings. It needs recent local data before any real use. The code is on GitHub. Thank you!" |
