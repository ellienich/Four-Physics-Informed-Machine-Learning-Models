## -------------------------------------------------
## Import libraries
## -------------------------------------------------

from initialise_PINN import *

## -------------------------------------------------
## Evaluate Model
## -------------------------------------------------
# Load model
print(load_path)
comp_model = compressor_PINN.load(load_path, PHYSICS)
PLOT_PHYSICS = False
SAVE_PREDICTIONS = True
print(f"Physics={comp_model.physics}")

# Predict
Y_train_pred_norm = comp_model.model(X_train_norm)
Y_val_pred_norm = comp_model.model(X_val_norm)
Y_test_pred_norm = comp_model.model(X_test_norm)

# Label normalisation parameters
nn_mean = {name: comp_model.y_mean[comp_model.data_indices[name]] for name in comp_model.nn_names}
nn_std = {name: comp_model.y_std[comp_model.data_indices[name]] for name in comp_model.nn_names}

# Denormalise nn outputs 
Y_train_pred_NN = {name: nd.denorm(Y_train_pred_norm[name], nn_mean[name], nn_std[name]) for name in comp_model.nn_names}
Y_val_pred_NN   = {name: nd.denorm(Y_val_pred_norm[name],   nn_mean[name], nn_std[name]) for name in comp_model.nn_names}
Y_test_pred_NN  = {name: nd.denorm(Y_test_pred_norm[name],  nn_mean[name], nn_std[name]) for name in comp_model.nn_names}

# True values 
true_values_train = nd.denorm(Y_train_norm, comp_model.y_mean, comp_model.y_std)
true_values_val   = nd.denorm(Y_val_norm,   comp_model.y_mean, comp_model.y_std)
true_values_test  = nd.denorm(Y_test_norm,  comp_model.y_mean, comp_model.y_std)

if PLOT_PHYSICS:
    physics_mean = {physics_name: comp_model.y_mean[comp_model.data_indices[data_name]] for data_name, physics_name in comp_model.physics_pairs}
    physics_std = {physics_name: comp_model.y_std[comp_model.data_indices[data_name]] for data_name, physics_name in comp_model.physics_pairs}

    # Denormalise physics outputs 
    Y_train_pred_phys = {name: nd.denorm(Y_train_pred_norm[name], physics_mean[name], physics_std[name]) for name in physics_mean}
    Y_val_pred_phys   = {name: nd.denorm(Y_val_pred_norm[name],   physics_mean[name], physics_std[name]) for name in physics_mean}
    Y_test_pred_phys  = {name: nd.denorm(Y_test_pred_norm[name],  physics_mean[name], physics_std[name]) for name in physics_mean}

    # Train arrays
    Y_train_pred_NN_arr   = comp_model.pred_dict_to_array(Y_train_pred_NN,   comp_model.nn_names)
    Y_train_pred_phys_arr = comp_model.pred_dict_to_array(Y_train_pred_phys, [p for _, p in comp_model.physics_pairs])
    Y_train_true_arr      = np.asarray(true_values_train)

    # Val arrays
    Y_val_pred_NN_arr   = comp_model.pred_dict_to_array(Y_val_pred_NN,   comp_model.nn_names)
    Y_val_pred_phys_arr = comp_model.pred_dict_to_array(Y_val_pred_phys, [p for _, p in comp_model.physics_pairs])
    Y_val_true_arr      = np.asarray(true_values_val)

    # Test arrays
    Y_test_pred_NN_arr   = comp_model.pred_dict_to_array(Y_test_pred_NN,   comp_model.nn_names)
    Y_test_pred_phys_arr = comp_model.pred_dict_to_array(Y_test_pred_phys, [p for _, p in comp_model.physics_pairs])
    Y_test_true_arr      = np.asarray(true_values_test)

else:
    # Train arrays
    Y_train_pred_NN_arr   = comp_model.pred_dict_to_array(Y_train_pred_NN,   comp_model.nn_names)
    Y_train_pred_phys_arr = None
    Y_train_true_arr      = np.asarray(true_values_train)

    # Val arrays
    Y_val_pred_NN_arr   = comp_model.pred_dict_to_array(Y_val_pred_NN,   comp_model.nn_names)
    Y_val_pred_phys_arr = None
    Y_val_true_arr      = np.asarray(true_values_val)

    # Test arrays
    Y_test_pred_NN_arr   = comp_model.pred_dict_to_array(Y_test_pred_NN,   comp_model.nn_names)
    Y_test_pred_phys_arr = None
    Y_test_true_arr      = np.asarray(true_values_test)

# Physics predictions
physics_predictions_train = [
    {
        "index":  comp_model.data_indices[data_name],
        "values": Y_train_pred_phys_arr[:, i],
        "label":  physics_name
    }
    for i, (data_name, physics_name) in enumerate(comp_model.physics_pairs)
] if PLOT_PHYSICS else []
physics_predictions_val = [
    {
        "index":  comp_model.data_indices[data_name],
        "values": Y_val_pred_phys_arr[:, i],
        "label":  physics_name
    }
    for i, (data_name, physics_name) in enumerate(comp_model.physics_pairs)
] if PLOT_PHYSICS else []
physics_predictions_test = [
    {
        "index":  comp_model.data_indices[data_name],
        "values": Y_test_pred_phys_arr[:, i],
        "label":  physics_name
    }
    for i, (data_name, physics_name) in enumerate(comp_model.physics_pairs)
] if PLOT_PHYSICS else []

# Evaluate
train_results = comp_model.evaluate_model(Y_train_pred_NN_arr, Y_train_true_arr,
                                var_names=comp_model.nn_names,
                                physics_predictions=physics_predictions_train)
print("Train Results:\n", train_results)

val_results = comp_model.evaluate_model(Y_val_pred_NN_arr, Y_val_true_arr,
                                var_names=comp_model.nn_names,
                                physics_predictions=physics_predictions_val)
print("Validation Results:\n", val_results)

test_results = comp_model.evaluate_model(Y_test_pred_NN_arr, Y_test_true_arr,
                                var_names=comp_model.nn_names,
                                physics_predictions=physics_predictions_test)
print("Test Results:\n", test_results)

comp_model.save_results(results_file, version, "train", train_results)
comp_model.save_results(results_file, version, "val", val_results)
comp_model.save_results(results_file, version, "test", test_results)

## -------------------------------------------------
# Generate plots
## -------------------------------------------------
# Training loss
comp_model.plot_loss(result_path=results_path)

# Evaluation plots
print("Train")
comp_model.plot_fit(Y_train_pred_NN_arr, Y_train_true_arr, result_path=results_path, type="train", var_names=comp_model.nn_names, physics_predictions=physics_predictions_train)
comp_model.plot_residuals(Y_train_pred_NN_arr, Y_train_true_arr, result_path=results_path, type="train", var_names=comp_model.nn_names, physics_predictions=physics_predictions_train)

print("Validation")
comp_model.plot_fit(Y_val_pred_NN_arr, Y_val_true_arr, result_path=results_path, type="val", var_names=comp_model.nn_names, physics_predictions=physics_predictions_val)
comp_model.plot_residuals(Y_val_pred_NN_arr, Y_val_true_arr, result_path=results_path, type="val", var_names=comp_model.nn_names, physics_predictions=physics_predictions_val)

print("Test")
comp_model.plot_fit(Y_test_pred_NN_arr, Y_test_true_arr, result_path=results_path, type="test", var_names=comp_model.nn_names, physics_predictions=physics_predictions_test)
comp_model.plot_residuals(Y_test_pred_NN_arr, Y_test_true_arr, result_path=results_path, type="test", var_names=comp_model.nn_names, physics_predictions=physics_predictions_test)


comp_model.plot_prediction(Y_test_pred_NN_arr, Y_test_true_arr, result_path=results_path, type="test", var_names=comp_model.nn_names, physics_predictions=physics_predictions_test, ymin_zero=True)
comp_model.plot_residuals_vs_true(Y_test_pred_NN_arr, Y_test_true_arr, result_path=results_path, type="test", var_names=comp_model.nn_names, physics_predictions=physics_predictions_test)

## -------------------------------------------------
# Generate plots
## -------------------------------------------------
if SAVE_PREDICTIONS == True:
    import pandas as pd

    def save_predictions_csv(pred, true, split, var_names):
        df = pd.DataFrame()

        for i, name in enumerate(var_names):
            df[f"{name}_true"] = true[:, i]
            df[f"{name}_pred"] = pred[:, i]
            df[f"{name}_error"] = pred[:, i] - true[:, i]

        save_file = os.path.join(predictions_path, f"loss_function_gen_{split}_predictions.csv")
        df.to_csv(save_file, index=False)

        print(f"Saved {split} predictions to:")
        print(save_file)

    # Save train, validation and test predictions
    save_predictions_csv(
        Y_train_pred_NN_arr,
        Y_train_true_arr,
        "train",
        comp_model.nn_names
    )

    save_predictions_csv(
        Y_val_pred_NN_arr,
        Y_val_true_arr,
        "validation",
        comp_model.nn_names,
    )

    save_predictions_csv(
        Y_test_pred_NN_arr,
        Y_test_true_arr,
        "test",
        comp_model.nn_names,
    )  