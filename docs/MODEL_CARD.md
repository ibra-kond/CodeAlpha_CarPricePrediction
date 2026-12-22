# Model card: used vehicle price

| | |
|---|---|
| Model | `depreciation_rule`: price = price when new x (1 - 0.1095) ^ age |
| Learned parameters | 1 (median yearly loss of value), plus 2 range widths |
| Reference year | 2018, frozen |
| Output | selling price in lakh INR (assumed unit), 80% range, warnings |
| Versions | stored in `models/metadata.json` with seed, data fingerprint and training domain |

## Intended use

Learning, demonstration, and a template for retraining on better data.

## Uses to avoid

Setting a real price, lending, insurance, taxation, or any automated decision. Any country other
than India, any period after 2018, trucks and other vehicle types.

## Data

301 listings from Kaggle (CC0), 2 exact duplicates removed: 198 cars and 101 two-wheelers.
239 rows for training, 60 for the test. How the listings were collected is not documented.

## Performance on the test set

| Group | Rows | MAE | Median relative error | Coverage of the 80% range |
|---|---|---|---|---|
| All | 60 | 0.573 | 10.8% | 86.7% |
| Cars | 40 | 0.826 | 10.5% | 87.5% |
| Two-wheelers | 20 | 0.068 | 12.5% | 85.0% |

95% bootstrap interval of the MAE: 0.407 to 0.762. Always predicting the median price gives 3.564.
The price range goes from -20% to +24% around the estimate for cars, -25% to +33% for two-wheelers.

## Biases and limits

- **Representation**: a few models dominate (Honda City, Corolla Altis). Expensive cars, CNG and
  vehicles with several owners are rare.
- **Ignored characteristics**: distance, fuel, seller, gearbox and owners do not change the estimate.
  A vehicle with very high or very low distance is probably mispriced.
- **Models that depreciate faster** than average are overestimated (Corolla Altis in the test).
- **Missing information**: brand, power, condition, location, listing date.
- **Coverage** holds on average for similar vehicles. The cross-conformal method is approximate, and
  60 test rows cannot measure coverage precisely.

## Maintenance

Read the drift report monthly, or every 1,000 predictions. Retrain on alert (index of 0.25 or more),
or when recent sales leave the 80% range more than 30% of the time. A new model is promoted only if
it is at least as good on rows unseen by both models.
