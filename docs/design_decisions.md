# Design decisions

## Why StandardScaler before logistic regression? What would go wrong without it?
- Features can have very different scales, like transaction amount in dollars and a yes/no flag coded as 0 or 1. With the default L2 regularization,
 a feature measured in larger units can have the same effect on a prediction with a smaller coefficient, so it gets penalized less.
   StandardScaler puts features on a comparable scale and can help the solver converge. Without scaling, the model can still work, but the units can affect what it learns.
## Why report PR AUC as well as ROC AUC when fraud is under 1% of transactions?
- When fraud is under 1%, even a small false-positive rate can flag a lot of legitimate transactions. 
ROC AUC measures how well the model ranks fraud above normal transactions. PR AUC adds the view that matters for a fraud review queue: 
as we catch more of the actual fraud, how many of our alerts are truly fraud?
## Why fit the model only on X_train, and never on the test set?
- The test set is meant to simulate new data that the model has never seen. 
If we fit the model on the test set, we are leaking information about the test set into the model, 
which can lead to overfitting and an overly optimistic estimate of performance. 
The model should only be evaluated on data it has not been trained on.

 

## Why can probability × amount save the same dollars with fewer alerts?
 - Probability alone puts the most suspicious transactions first.
 Multiplying by amount puts the transactions with the most expected fraud dollars at stake first.
 For example, a 20% fraud chance on $500 represents $100 in expected fraud loss, while an 80% chance on $50 represents $40.
 If each alert takes one review and catching fraud prevents the full loss,
 that ordering can reach the same dollar target with fewer reviews.

## What happens if review cost rises from $9 to $30?
- The break-even threshold goes up. With a score of probability × amount,
 an alert now needs to prevent at least $30 in expected loss to cover its review cost.
 For example, a transaction with $20 in expected fraud loss clears the $9 cutoff but falls below the $30 cutoff.