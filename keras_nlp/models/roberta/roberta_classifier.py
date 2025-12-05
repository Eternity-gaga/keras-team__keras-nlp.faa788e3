# Copyright 2022 The KerasNLP Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""RoBERTa task specific models and heads."""

import copy

from tensorflow import keras

from keras_nlp.models.roberta.roberta_backbone import RobertaBackbone
from keras_nlp.models.roberta.roberta_backbone import roberta_kernel_initializer
from keras_nlp.models.roberta.roberta_presets import backbone_presets
from keras_nlp.utils.python_utils import classproperty
from keras_nlp.utils.python_utils import format_docstring


@keras.utils.register_keras_serializable(package="keras_nlp")
class RobertaClassifier(keras.Model):
    """RoBERTa encoder model with a classification head.

    Disclaimer: Pre-trained models are provided on an "as is" basis, without
    warranties or conditions of any kind. The underlying model is provided by a
    third party and subject to a separate license, available
    [here](https://github.com/facebookresearch/fairseq).

    Args:
        backbone: A `keras_nlp.models.Roberta` instance.
        num_classes: int. Number of classes to predict.
        hidden_dim: int. The size of the pooler layer.

    Example usage:
    ```python
    input_data = {
        "token_ids": tf.ones(shape=(1, 12), dtype=tf.int64),
        "padding_mask": tf.constant(
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], shape=(1, 12)),
    }

    # Randomly initialized RoBERTa encoder
    model = keras_nlp.models.RobertaBackbone(
        vocabulary_size=50265,
        num_layers=12,
        num_heads=12,
        hidden_dim=768,
        intermediate_dim=3072,
        max_sequence_length=12
    )
    classifier = keras_nlp.models.RobertaClassifier(model, 4)
    logits = classifier(input_data)

    # Access backbone programatically (e.g., to change `trainable`)
    classifier.backbone.trainable = False
    ```
    """

    def __init__(self, backbone, num_classes=2, hidden_dim=None, dropout=0.0,
        **kwargs):
        """TODO: Implement this function"""
        # Inputs
        inputs = backbone.input
    
        # Forward pass through backbone
        backbone_outputs = backbone(inputs)
        sequence_output = backbone_outputs["sequence_output"]
        pooled_output = sequence_output[:, 0, :]  # Take <s> token (equiv. to [CLS])
    
        # Hidden dim defaults to backbone hidden dim
        if hidden_dim is None:
            hidden_dim = backbone.hidden_dim
    
        # Pooler layer
        pooled_output = keras.layers.Dense(
            hidden_dim,
            activation="tanh",
            kernel_initializer=roberta_kernel_initializer(),
            name="pooler_dense",
        )(pooled_output)
    
        # Dropout
        pooled_output = keras.layers.Dropout(dropout)(pooled_output)
    
        # Classifier head
        logits = keras.layers.Dense(
            num_classes,
            kernel_initializer=roberta_kernel_initializer(),
            name="classifier",
        )(pooled_output)
    
        # Instantiate via parent class
        super().__init__(inputs=inputs, outputs=logits, **kwargs)
    
        # Assign references
        self._backbone = backbone
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.dropout = dropout

    @property
    def backbone(self):
        """A `keras_nlp.models.Roberta` instance providing the encoder submodel."""
        return self._backbone

    def get_config(self):
        return {
            "backbone": keras.layers.serialize(self.backbone),
            "num_classes": self.num_classes,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "name": self.name,
            "trainable": self.trainable,
        }

    @classmethod
    def from_config(cls, config):
        if "backbone" in config:
            config["backbone"] = keras.layers.deserialize(config["backbone"])
        return cls(**config)

    @classproperty
    def presets(cls):
        return copy.deepcopy(backbone_presets)

    @classmethod
    @format_docstring(names=", ".join(backbone_presets))
    def from_preset(
        cls,
        preset,
        load_weights=True,
        **kwargs,
    ):
        """Create a classification model from a preset architecture and weights.

        Args:
            preset: string. Must be one of {{names}}.
            load_weights: Whether to load pre-trained weights into model.
                Defaults to `True`.

        Examples:
        ```python
        input_data = {
            "token_ids": tf.ones(shape=(1, 12), dtype=tf.int64),
            "padding_mask": tf.constant(
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], shape=(1, 12)
            ),
        }

        # Load backbone architecture and weights from preset
        classifier = keras_nlp.models.RobertaClassifier.from_preset(
            "roberta_base",
            num_classes=4,
        )
        output = classifier(input_data)

        # Load randomly initialized model from preset architecture
        classifier = keras_nlp.models.RobertaClassifier.from_preset(
            "roberta_base",
            load_weights=False,
            num_classes=4,
        )
        output = classifier(input_data)
        ```
        """
        # Check if preset is backbone-only model
        if preset in RobertaBackbone.presets:
            backbone = RobertaBackbone.from_preset(preset, load_weights)
            return cls(backbone, **kwargs)

        # Otherwise must be one of class presets
        # Currently no classifier-level presets, so must throw.
        if preset not in cls.presets:
            raise ValueError(
                "`preset` must be one of "
                f"""{", ".join(cls.presets)}. Received: {preset}."""
            )
