# AVAICoursework
An exploration of three different techniques to solve super-resolution. This repository contains implementations of Deep Image Prior (DIP), SIREN, and the Enhanced Deep Super-Resolution Network (EDSR). 

These three techniques and their associated results can be found in the **code** folder under DIP, INR, and EDSR respectively.

## Deep Image Prior

Can be run using:

```
python DIP.py
```

and has the following unique optional arguments:
- `--reg-noise-std` - standard deviation of the Gaussian noise used to perturb the network input,

without any arguments it will fit to image 0801 of the validation set.

## SIREN (INR)

Can be run using:

```
python inr.py
```

and has the following unique optional arguments:
- `--omega` - `first_omega_0` value to be used in the SIREN architecture,
- `--hidden-features` - `hidden_features` value to be used in the SIREN architecture,
- `--hidden-layers` - `hidden_layers` value to be used in the SIREN architecture,

without any arguments it will fit to image 0801 of the validation set.

## Enhanced Deep Super-Resolution Network

Can be run using:

```
python edsr.py
```

and has the following unique optional arguments:
- `--patch-size` - size of patches used for training,
- `--batch-size` - size of batches used for training,
- `--epochs` - number of epochs to train for,
- `--repeats` - number of patches of each image are used per epoch,
- `--num-workers` - `num_workers` value to be used in the `DataLoader`,
- `--pre-trained` - location of pre-trained model to use to initialise training parameters,
- `--save` - runs a function to save the output of the trained model on `--img-id`,

without any arguments it will train a new model for the task of x8 super-resolution.

## Shared Arguments

- `--img-id` - image ID to use,
- `--scale` - scale of degradation,
- `--crop` - size of crop to apply to images,
- `--iters` (not for EDSR) - number of iterations to fit image,
- `--learning-rate` - learning rate used for optimiser,
- `--seed` - seed for stochastic processes,
- `--noise-sigma` - standard deviation of noise to degrade image,
- `--tune-hyperparams` (not for EDSR) - run hyperparameter tuning,
- `--tune-images` - images used for hyperparameter tuning,
- `--eval` - run evaluation loop to collect results over validation set (- `tune_images`),
- `--out` - where to store outputs,
- `--eval-step` - step between evaluation images,

Further information about the arguments can be viewed within the code.
