# FIC-Oriented Joint Optimization Framework

This folder contains the framework code. Due to confidentiality reasons, we are unable to disclose the source code of the simulation case.

## Included

*   HGT representation encoder.

*   FPGN policy generator.

*   Policy evaluator with uncertainty, covariance, strict-FIC probability, violation-risk, and contract-valid auxiliary heads.

*   Training losses for Gaussian F/I/C delta prediction, joint covariance modeling, strict-FIC auxiliary supervision, and policy learning.

*   Smart-contract translation and validation utilities.

*   Bounded LLM semantic calibration interface.

*   A model-only training entry point: `run_train.py`.

*   A synthetic model-interface trainer: `training/model_only_train.py`.

## Quick Check

Run a minimal training pass:

```powershell
python run_train.py --mode smoke --device cpu --checkpoint-dir checkpoints\smoke_model_only
```

This command trains the generator, evaluator, and joint model path for a few steps and writes checkpoints.

## Longer Model-Only Training

```powershell
python run_train.py --mode all --device cpu --checkpoint-dir checkpoints\model_only_full --generator-steps 100 --evaluator-steps 100 --joint-steps 100
```

If CUDA is available:

```powershell
python run_train.py --mode all --device cuda --checkpoint-dir checkpoints\model_only_full
```

## Main Files

*   `config.py`: model, training, and path settings.

*   `models/`: encoder, generator, evaluator, and losses.

*   `training/model_only_train.py`: model-only training data factory and training loops.

*   `automation/`: smart-contract mapping and validation utilities.

*   `inference/`: bounded LLM calibration interface.

*   `utils/`: reward and utility helpers.

