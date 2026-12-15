# Two classifiers for the same cell embeddings. Start with the linear baseline.

import tensorflow.keras as K

def build_linear_classifier(input_size, learning_rate):

    input_layer = K.layers.Input(shape=(input_size,))
    # One weighted sum plus a bias gives a linear decision boundary.
    # The sigmoid turns that score into a probability for class 1.
    output_layer = K.layers.Dense(1, activation='sigmoid', kernel_initializer='zeros')(input_layer)

    model = K.models.Model(
        inputs=input_layer,
        outputs=output_layer,
        name='linear_classifier_adam'
    )

    # Binary cross-entropy uses the probabilities from the sigmoid output.
    # Accuracy, precision, and recall use 0.5. The AUC metrics vary the threshold.
    model.compile(
        optimizer=K.optimizers.Adam(learning_rate),
        loss=K.losses.BinaryCrossentropy(from_logits=False),
        metrics=[
            K.metrics.BinaryAccuracy(name="accuracy", threshold=0.5),
            K.metrics.Precision(name="precision", thresholds=0.5),
            K.metrics.Recall(name="recall", thresholds=0.5),
            K.metrics.AUC(name="auroc", curve="ROC"),
            K.metrics.AUC(name="auprc", curve="PR"),
        ],
        steps_per_execution=10,
        jit_compile=True
    )

    parameters = model.count_params()
    print(f"Number of parameters: {parameters:,}", flush=True)

    return model


def build_MLP(input_size, width, n_layers, learning_rate):

    # Optional nonlinear comparison using the same inputs and binary output.
    input_layer = K.layers.Input(shape=(input_size,))
    x = input_layer

    for _ in range(n_layers):
        x_add = K.layers.LayerNormalization(epsilon=1e-6)(x)
        x_add = K.layers.Dense(width, activation='relu')(x_add)
        # Project back to the input width so the block can add its input to its output.
        x_add = K.layers.Dense(input_size)(x_add)

        x = K.layers.Add()([x, x_add])

    output_layer = K.layers.Dense(1, activation='sigmoid', kernel_initializer='zeros')(x)

    model = K.models.Model(
        inputs=input_layer,
        outputs=output_layer,
        name='linear_classifier_adam'
    )

    model.compile(
        optimizer=K.optimizers.Adam(learning_rate),
        loss=K.losses.BinaryCrossentropy(from_logits=False),
        metrics=[
            K.metrics.BinaryAccuracy(name="accuracy", threshold=0.5),
            K.metrics.Precision(name="precision", thresholds=0.5),
            K.metrics.Recall(name="recall", thresholds=0.5),
            K.metrics.AUC(name="auroc", curve="ROC"),
            K.metrics.AUC(name="auprc", curve="PR"),
        ],
        steps_per_execution=10,
        jit_compile=True
    )

    parameters = model.count_params()
    print(f"Number of parameters: {parameters:,}", flush=True)

    return model

