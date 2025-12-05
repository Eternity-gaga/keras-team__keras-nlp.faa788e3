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

"""Transformer decoder block implementation based on `keras.layers.Layer`."""

import tensorflow as tf
from tensorflow import keras

from keras_nlp.utils.keras_utils import clone_initializer

from keras_nlp.layers.transformer_layer_utils import (  # isort:skip
    compute_causal_mask,
    merge_padding_and_attention_mask,
)


@keras.utils.register_keras_serializable(package="keras_nlp")
class TransformerDecoder(keras.layers.Layer):
    def __init__(
        self,
        intermediate_dim,
        num_heads,
        dropout=0,
        activation="relu",
        layer_norm_epsilon=1e-05,
        kernel_initializer="glorot_uniform",
        bias_initializer="zeros",
        normalize_first=False,
        name=None,
        **kwargs
    ):
        super().__init__(name=name, **kwargs)
        self.intermediate_dim = intermediate_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.activation = keras.activations.get(activation)
        self.layer_norm_epsilon = layer_norm_epsilon
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.bias_initializer = keras.initializers.get(bias_initializer)
        self.normalize_first = normalize_first
        self._built = False
        self._has_cross_attention = None

        # Initialize layers
        self._self_attention_layer = keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=intermediate_dim // num_heads,
            dropout=dropout,
            kernel_initializer=clone_initializer(self.kernel_initializer),
            bias_initializer=clone_initializer(self.bias_initializer),
        )
        self._cross_attention_layer = keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=intermediate_dim // num_heads,
            dropout=dropout,
            kernel_initializer=clone_initializer(self.kernel_initializer),
            bias_initializer=clone_initializer(self.bias_initializer),
        )
        self._feedforward_layer = keras.Sequential([
            keras.layers.Dense(
                intermediate_dim,
                activation=self.activation,
                kernel_initializer=clone_initializer(self.kernel_initializer),
                bias_initializer=clone_initializer(self.bias_initializer),
            ),
            keras.layers.Dense(
                intermediate_dim,
                kernel_initializer=clone_initializer(self.kernel_initializer),
                bias_initializer=clone_initializer(self.bias_initializer),
            ),
        ])
        self._self_attention_norm = keras.layers.LayerNormalization(
            epsilon=layer_norm_epsilon
        )
        self._cross_attention_norm = keras.layers.LayerNormalization(
            epsilon=layer_norm_epsilon
        )
        self._feedforward_norm = keras.layers.LayerNormalization(
            epsilon=layer_norm_epsilon
        )
        self._self_attention_dropout = keras.layers.Dropout(dropout)
        self._cross_attention_dropout = keras.layers.Dropout(dropout)
        self._feedforward_dropout = keras.layers.Dropout(dropout)

    def _build(self, input_shape, has_cross_attention):
        if self._built:
            return
        self._built = True
        self._has_cross_attention = has_cross_attention

    def call(
        self,
        decoder_sequence,
        encoder_sequence=None,
        decoder_padding_mask=None,
        decoder_attention_mask=None,
        encoder_padding_mask=None,
        encoder_attention_mask=None,
    ):
        has_cross_attention = encoder_sequence is not None
        self._build(decoder_sequence.shape, has_cross_attention)

        # Compute self-attention mask
        batch_size = tf.shape(decoder_sequence)[0]
        input_length = output_length = tf.shape(decoder_sequence)[1]
        causal_mask = compute_causal_mask(batch_size, input_length, output_length)
        decoder_mask = merge_padding_and_attention_mask(
            decoder_sequence, decoder_padding_mask, decoder_attention_mask
        )
        if decoder_mask is not None:
            decoder_mask = decoder_mask & causal_mask
        else:
            decoder_mask = causal_mask

        # Self attention block
        residual = decoder_sequence
        if self.normalize_first:
            decoder_sequence = self._self_attention_norm(decoder_sequence)
        
        attention_output = self._self_attention_layer(
            decoder_sequence,
            decoder_sequence,
            attention_mask=decoder_mask,
        )
        attention_output = self._self_attention_dropout(attention_output)
        attention_output = residual + attention_output
        if not self.normalize_first:
            attention_output = self._self_attention_norm(attention_output)

        # Cross attention block (if encoder sequence provided)
        if has_cross_attention:
            residual = attention_output
            if self.normalize_first:
                attention_output = self._cross_attention_norm(attention_output)
            
            encoder_mask = merge_padding_and_attention_mask(
                encoder_sequence, encoder_padding_mask, encoder_attention_mask
            )
            attention_output = self._cross_attention_layer(
                attention_output,
                encoder_sequence,
                attention_mask=encoder_mask,
            )
            attention_output = self._cross_attention_dropout(attention_output)
            attention_output = residual + attention_output
            if not self.normalize_first:
                attention_output = self._cross_attention_norm(attention_output)

        # Feedforward block
        residual = attention_output
        if self.normalize_first:
            attention_output = self._feedforward_norm(attention_output)
        
        feedforward_output = self._feedforward_layer(attention_output)
        feedforward_output = self._feedforward_dropout(feedforward_output)
        feedforward_output = residual + feedforward_output
        if not self.normalize_first:
            feedforward_output = self._feedforward_norm(feedforward_output)

        return feedforward_output

    def get_config(self):
        config = super().get_config()
        config.update({
            "intermediate_dim": self.intermediate_dim,
            "num_heads": self.num_heads,
            "dropout": self.dropout,
            "activation": keras.activations.serialize(self.activation),
            "layer_norm_epsilon": self.layer_norm_epsilon,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "bias_initializer": keras.initializers.serialize(self.bias_initializer),
            "normalize_first": self.normalize_first,
        })
        return config
