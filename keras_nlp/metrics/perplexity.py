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

"""Perplexity metric."""

import tensorflow as tf
from tensorflow import keras


@keras.utils.register_keras_serializable(package="keras_nlp")
class Perplexity(keras.metrics.Metric):
    """Perplexity metric.

    This class implements the perplexity metric. In short, this class calculates
    the cross entropy loss and takes its exponent.
    Note: This implementation is not suitable for fixed-size windows.

    Args:
        from_logits: bool. If True, `y_pred` (input to `update_state()`) should
            be the logits as returned by the model. Otherwise, `y_pred` is a
            tensor of probabilities.
        mask_token_id: int. ID of the token to be masked. If provided, the mask
            is computed for this class. Note that if this field is provided, and
            if the `sample_weight` field in `update_state()` is also provided,
            we will compute the final `sample_weight` as the element-wise
            product of the mask and the `sample_weight`.
        dtype: string or tf.dtypes.Dtype. Precision of metric computation. If
               not specified, it defaults to tf.float32.
        name: string. Name of the metric instance.
        **kwargs: Other keyword arguments.

    Examples:

    1. Calculate perplexity by calling update_state() and result().
    1.1. `sample_weight`, and `mask_token_id` are not provided.
    >>> tf.random.set_seed(42)
    >>> perplexity = keras_nlp.metrics.Perplexity(name="perplexity")
    >>> target = tf.random.uniform(
    ...     shape=[2, 5],  maxval=10, dtype=tf.int32, seed=42)
    >>> logits = tf.random.uniform(shape=(2, 5, 10), seed=42)
    >>> perplexity.update_state(target, logits)
    >>> perplexity.result()
    <tf.Tensor: shape=(), dtype=float32, numpy=11.8781595>

    1.2. `sample_weight` specified (masking token with ID 0).
    >>> tf.random.set_seed(42)
    >>> perplexity = keras_nlp.metrics.Perplexity(name="perplexity")
    >>> target = tf.random.uniform(
    ...     shape=[2, 5],  maxval=10, dtype=tf.int32, seed=42)
    >>> logits = tf.random.uniform(shape=(2, 5, 10), seed=42)
    >>> sample_weight = tf.cast(
    ...     tf.math.logical_not(tf.equal(target, 0)), tf.float32)
    >>> perplexity.update_state(target, logits, sample_weight)
    >>> perplexity.result()
    <tf.Tensor: shape=(), dtype=float32, numpy=13.1128>

    2. Call perplexity directly.
    >>> tf.random.set_seed(42)
    >>> perplexity = keras_nlp.metrics.Perplexity(name="perplexity")
    >>> target = tf.random.uniform(
    ...     shape=[2, 5],  maxval=10, dtype=tf.int32, seed=42)
    >>> logits = tf.random.uniform(shape=(2, 5, 10), seed=42)
    >>> perplexity(target, logits)
    <tf.Tensor: shape=(), dtype=float32, numpy=11.8781595>

    3. Provide the padding token ID and let the class compute the mask on its
       own.
    >>> tf.random.set_seed(42)
    >>> perplexity = keras_nlp.metrics.Perplexity(
    ...     name="perplexity", mask_token_id=0)
    >>> target = tf.random.uniform(
    ...     shape=[2, 5],  maxval=10, dtype=tf.int32, seed=42)
    >>> logits = tf.random.uniform(shape=(2, 5, 10), seed=42)
    >>> perplexity(target, logits)
    <tf.Tensor: shape=(), dtype=float32, numpy=13.1128>
    """

    def __init__(self, from_logits=False, mask_token_id=None, dtype=None,
        name='perplexity', **kwargs):
        super().__init__(name=name, dtype=dtype, **kwargs)
        self.from_logits = from_logits
        self.mask_token_id = mask_token_id
        self.total_loss = self.add_weight(name="total_loss", initializer="zeros")
        self.total_samples = self.add_weight(name="total_samples", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        if self.mask_token_id is not None:
            mask = tf.cast(tf.not_equal(y_true, self.mask_token_id), self.dtype)
            if sample_weight is not None:
                sample_weight = tf.cast(sample_weight, self.dtype)
                sample_weight = tf.multiply(sample_weight, mask)
            else:
                sample_weight = mask

        # Calculate cross entropy loss
        loss = keras.losses.sparse_categorical_crossentropy(
            y_true, y_pred, from_logits=self.from_logits
        )
        loss = tf.cast(loss, self.dtype)

        # Update state
        if sample_weight is not None:
            sample_weight = tf.cast(sample_weight, self.dtype)
            loss = tf.multiply(loss, sample_weight)
            num_samples = tf.reduce_sum(sample_weight)
        else:
            num_samples = tf.cast(tf.size(y_true), self.dtype)

        self.total_loss.assign_add(tf.reduce_sum(loss))
        self.total_samples.assign_add(num_samples)

    def result(self):
        avg_loss = self.total_loss / self.total_samples
        return tf.exp(avg_loss)

    def reset_state(self):
        self.total_loss.assign(0.0)
        self.total_samples.assign(0.0)

    def get_config(self):
        config = {
            "from_logits": self.from_logits,
            "mask_token_id": self.mask_token_id,
        }
        base_config = super().get_config()
        return {**base_config, **config}
