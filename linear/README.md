We create a linear model with input *N=28* and parameters *M=20*, solved using elastic net regression. The design matrix is drawn from a Poisson distribution.

Generate data and train the model:
```
./train_eval_xcorr.py --model_N 28 --model_M 20 --data_size 40000 --iterations 40000 --evaluations 3000 --load_data 0 --DNN_hidden 400 --DNN_depth 16 --bound 1 --regularization 50 --initial_training 0 --seed 99 > X.out
```

Evaluate the trained model:
```
./eval_model.py --model_N 28 --model_M 20 --DNN_hidden 400 --DNN_depth 16 --seed 99 --evaluations 10000
```

### Results
![mean_0](mean_0.png)

The above image shows the recovered weak signal, compared to the residual (averaged). Ground truth in blue, recovered in orange.

![mean](mean.png)

The above image shows the recovered weak signal, compared to the residual, and the raw data (averaged 10000 samples). Ground truth in blue, recovered in orange.


Sat Nov 28 10:33:05 PM CET 2026
