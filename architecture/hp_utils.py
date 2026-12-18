import os
import contextlib

import numpy as np
import tensorflow as tf

import config_newer as config
from initialise_newer import initialise
from train_new import _train_step, validate
from inference_newer import predict_dataset, denormalize_predictions, evaluate, results_to_df

# config attribute that holds each module's architecture dict
MODULES = {
    "pressure": "PRESSURE_NET",
    "enthalpy": "ENTHALPY_NET",
    "mdot": "MDOT_NET",
    "power": "POWER_NET",
}

BEST_PARAMS_FILE = os.path.join("results_new", "optuna_best_params.json")


#------------------------------------------------------------------
# Config overrides
#------------------------------------------------------------------

@contextlib.contextmanager
def override_config(**overrides):
    """Temporarily set config_new.<NAME> = value; always restored afterwards."""
    saved = {k: getattr(config, k) for k in overrides}
    try:
        for k, v in overrides.items():
            setattr(config, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(config, k, v)


def params_to_overrides(p):
    """Optuna params dict (trial.params / study.best_params) -> config overrides."""
    overrides = {
        attr: {**getattr(config, attr),
               "hidden_layers": [p[f"{m}_units_l{i}"] for i in range(p[f"{m}_n_layers"])]}
        for m, attr in MODULES.items()
    }
    overrides.update(
        ACTIVATION=p["activation"],
        DROPOUT_RATE=p["dropout_rate"],
        L2=p["l2"],
        LEARNING_RATE=p["learning_rate"],
        LOSS_WEIGHTS={k: p.get(f"loss_w_{k}", v) for k, v in config.LOSS_WEIGHTS.items()},
        PHYSICS_WEIGHTS={k: p.get(f"phys_w_{k}", v) for k, v in config.PHYSICS_WEIGHTS.items()},
    )
    return overrides


#------------------------------------------------------------------
# Train one model (no saving)
#------------------------------------------------------------------

def train_one_run(overrides=None, seed=None):
    """
    Train a fresh model with config overrides (and optionally a seed, which
    controls init, dropout, shuffling AND the train/val split via initialise()).

    Returns model (best weights restored), ctx (data + normalisation), best_val_loss.
    """
    overrides = dict(overrides or {})
    if seed is not None:
        overrides["SEED"] = seed

    with override_config(**overrides):
        ctx = initialise()
        model = ctx["model"]
        loss_fn = ctx["loss"]
        optimizer = ctx["optimizer"]
        train_dataset = ctx["train_dataset"]
        val_dataset = ctx["val_dataset"]

        best_val = np.inf
        patience_counter = 0
        best_weights = model.get_weights()
        train_step = tf.function(_train_step)

        for epoch in range(config.EPOCHS):
            for x_batch, y_batch in train_dataset:
                train_step(model, loss_fn, optimizer, x_batch, y_batch)

            val_loss, _ = validate(model, val_dataset, loss_fn)

            if val_loss < best_val - config.MIN_DELTA:
                best_val = val_loss
                patience_counter = 0
                best_weights = model.get_weights()
            else:
                patience_counter += 1

            if config.EARLY_STOPPING and patience_counter >= config.PATIENCE:
                break

        model.set_weights(best_weights)

    return model, ctx, float(best_val)


#------------------------------------------------------------------
# Scoring
#------------------------------------------------------------------

def val_score_per_key(model, ctx):
    """
    Scale-free validation error per output: MSE / Var(true)  (= 1 - R2).
    Computed in physical units so the derived P_high (= P_low + P_diff) is
    included, and divided by the target variance so that m_dot and the
    pressures can be averaged on the same scale.
    """
    pred, true = predict_dataset(model, ctx["X_val"], ctx["Y_val"])
    pred = denormalize_predictions(pred, ctx["normalization"])
    true = denormalize_predictions(true, ctx["normalization"])
    return {k: float(np.mean((pred[k] - true[k]) ** 2) / np.var(true[k])) for k in pred}


def test_results_df(model, ctx):
    """Denormalised test-set metrics, one row per output (same as inference_new)."""
    pred, true = predict_dataset(model, ctx["X_test"], ctx["Y_test"])
    pred = denormalize_predictions(pred, ctx["normalization"])
    true = denormalize_predictions(true, ctx["normalization"])
    return results_to_df(evaluate(pred, true))