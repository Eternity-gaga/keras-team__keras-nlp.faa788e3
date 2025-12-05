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

""" Utility functions for `TransformerEncoder` and `TransformerDecoder`."""

import tensorflow as tf
from absl import logging


def compute_causal_mask(inputs):
    input_shape = tf.shape(inputs)
    batch_size, sequence_length = input_shape[0], input_shape[1]
    i = tf.range(sequence_length)[:, tf.newaxis]
    j = tf.range(sequence_length)
    mask = tf.cast(i >= j, dtype="int32")
    mask = tf.reshape(mask, (1, input_shape[1], input_shape[1]))
    mult = tf.concat(
        [
            tf.expand_dims(batch_size, -1),
            tf.constant([1, 1], dtype=tf.int32),
        ],
        axis=0,
    )
    return tf.tile(mask, mult)


def merge_padding_and_attention_mask(inputs, padding_mask, attention_mask):
    """Merge padding mask with users' customized mask.

    Args:
        inputs: the input sequence.
        padding_mask: the 1D padding mask, of shape
            [batch_size, sequence_length].
        attention_mask: the 2D customized mask, of shape
            [batch_size, sequence1_length, sequence2_length].

    Return:
        A merged 2D mask or None. If only `padding_mask` is provided, the
        returned mask is padding_mask with one additional axis.
    """
    if padding_mask is not None:
        # Expand padding mask dimensions to be [batch_size, 1, sequence_length]
        padding_mask = tf.cast(padding_mask[:, tf.newaxis, :], dtype=tf.int32)
        # Make the padding mask 2D by broadcasting along the second sequence dimension
        padding_mask = tf.minimum(padding_mask, tf.transpose(padding_mask, [0, 2, 1]))
    
    if padding_mask is not None and attention_mask is not None:
        return tf.cast(
            tf.minimum(
                tf.cast(padding_mask, dtype=tf.bool),
                tf.cast(attention_mask, dtype=tf.bool),
            ),
            dtype=tf.int32,
        )
    elif padding_mask is not None:
        return padding_mask
    elif attention_mask is not None:
        return tf.cast(attention_mask, dtype=tf.int32)
    else:
        return None
