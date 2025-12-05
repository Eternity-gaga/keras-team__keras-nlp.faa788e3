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
import random

import tensorflow as tf
from tensorflow import keras


@keras.utils.register_keras_serializable(package="keras_nlp")
class RandomDeletion(keras.layers.Layer):
    """Augments input by randomly deleting tokens.

    This layer comes in handy when you need to generate new data using deletion
    augmentation as described in the paper [EDA: Easy Data Augmentation
    Techniques for Boosting Performance on Text Classification Tasks]
    (https://arxiv.org/pdf/1901.11196.pdf). The layer expects the inputs to be
    pre-split into token level inputs. This allows control over the level of
    augmentation, you can split by character for character level swaps, or by
    word for word level swaps.

    Input should be either a `tf.RaggedTensor` or a dense `tf.Tensor`, and
    either rank-1 or rank-2.

    Args:
        rate: The probability of a token being chosen for deletion.
        max_deletions: The maximum number of tokens to delete.
        skip_list: A list of token values that should not be considered
            candidates for deletion.
        skip_fn: A function that takes as input a scalar tensor token and
            returns as output a scalar tensor True/False value. A value of
            True indicates that the token should not be considered a
            candidate for deletion. This function must be tracable--it
            should consist of tensorflow operations.
        skip_py_fn: A function that takes as input a python token value and
            returns as output `True` or `False`. A value of True
            indicates that should not be considered a candidate for deletion.
            Unlike the `skip_fn` argument, this argument need not be
            tracable--it can be any python function.
        seed: A seed for the random number generator.

    Examples:

    Word level usage.
    >>> keras.utils.set_random_seed(1337)
    >>> inputs=tf.strings.split(["Hey I like", "Keras and Tensorflow"])
    >>> augmenter=keras_nlp.layers.RandomDeletion(rate=0.4, seed=42)
    >>> augmented=augmenter(inputs)
    >>> tf.strings.reduce_join(augmented, separator=" ", axis=-1)
    <tf.Tensor: shape=(2,), dtype=string, numpy=array([b'I like', b'and'],
    dtype=object)>

    Character level usage.
    >>> keras.utils.set_random_seed(1337)
    >>> inputs=tf.strings.unicode_split(["Hey Dude", "Speed Up"], "UTF-8")
    >>> augmenter=keras_nlp.layers.RandomDeletion(rate=0.4, seed=42)
    >>> augmented=augmenter(inputs)
    >>> tf.strings.reduce_join(augmented, axis=-1)
    <tf.Tensor: shape=(2,), dtype=string, numpy=array([b'H Dude', b'pedUp'],
    dtype=object)>

    Usage with skip_list.
    >>> keras.utils.set_random_seed(1337)
    >>> inputs=tf.strings.split(["Hey I like", "Keras and Tensorflow"])
    >>> augmenter=keras_nlp.layers.RandomDeletion(rate=0.4,
    ...     skip_list=["Keras", "Tensorflow"], seed=42)
    >>> augmented=augmenter(inputs)
    >>> tf.strings.reduce_join(augmented, separator=" ", axis=-1)
    <tf.Tensor: shape=(2,), dtype=string,
    numpy=array([b'I like', b'Keras Tensorflow'], dtype=object)>

    Usage with skip_fn.
    >>> def skip_fn(word):
    ...     return tf.strings.regex_full_match(word, r"\\pP")
    >>> keras.utils.set_random_seed(1337)
    >>> inputs=tf.strings.split(["Hey I like", "Keras and Tensorflow"])
    >>> augmenter=keras_nlp.layers.RandomDeletion(rate=0.4,
    ...     skip_fn=skip_fn, seed=42)
    >>> augmented=augmenter(inputs)
    >>> tf.strings.reduce_join(augmented, separator=" ", axis=-1)
    <tf.Tensor: shape=(2,), dtype=string, numpy=array([b'I like', b'and'],
    dtype=object)>

    Usage with skip_py_fn.
    >>> def skip_py_fn(word):
    ...     return len(word) < 4
    >>> keras.utils.set_random_seed(1337)
    >>> inputs=tf.strings.split(["Hey I like", "Keras and Tensorflow"])
    >>> augmenter=RandomDeletion(rate=0.4,
    ...     skip_py_fn=skip_py_fn, seed=42)
    >>> augmented=augmenter(inputs)
    >>> tf.strings.reduce_join(augmented, separator=" ", axis=-1)
    <tf.Tensor: shape=(2,), dtype=string,
    numpy=array([b'Hey I', b'and Tensorflow'], dtype=object)>
    """

    def __init__(
        self,
        rate,
        max_deletions=None,
        skip_list=None,
        skip_fn=None,
        skip_py_fn=None,
        seed=None,
        name=None,
        **kwargs,
    ):
        # Check dtype and provide a default.
        if "dtype" not in kwargs or kwargs["dtype"] is None:
            kwargs["dtype"] = tf.int32
        else:
            dtype = tf.dtypes.as_dtype(kwargs["dtype"])
            if not dtype.is_integer and dtype != tf.string:
                raise ValueError(
                    "Output dtype must be one of `'string'`, `'int32'`, and "
                    f"`'int64'`. Received: dtype={dtype}"
                )

        super().__init__(name=name, **kwargs)
        self.rate = rate
        self.max_deletions = max_deletions
        self.seed = random.randint(1, 1e9) if seed is None else seed
        self._generator = tf.random.Generator.from_seed(self.seed)
        self.skip_list = skip_list
        self.skip_fn = skip_fn
        self.skip_py_fn = skip_py_fn
        if self.max_deletions is not None and self.max_deletions < 0:
            raise ValueError(
                "max_deletions must be non-negative."
                f"Received max_deletions={max_deletions}."
            )

        if self.rate > 1 or self.rate < 0:
            raise ValueError(
                "Rate must be between 0 and 1 (both inclusive)."
                f"Received: rate={rate}"
            )

        if [self.skip_list, self.skip_fn, self.skip_py_fn].count(None) < 2:
            raise ValueError(
                "Exactly one of `skip_list`, `skip_fn`, `skip_py_fn` must be "
                "provided."
            )

        if self.skip_list:
            self.StaticHashTable = tf.lookup.StaticHashTable(
                tf.lookup.KeyValueTensorInitializer(
                    tf.convert_to_tensor(self.skip_list),
                    tf.convert_to_tensor([True] * len(self.skip_list)),
                ),
                default_value=False,
            )

    def call(self, inputs):
        """Augments the input by randomly deleting tokens."""
        if isinstance(inputs, tf.RaggedTensor):
            return self._process_ragged_inputs(inputs)
        else:
            return self._process_dense_inputs(inputs)

    def _process_ragged_inputs(self, inputs):
        """Processes ragged tensor inputs."""
        # Convert to flat values and row splits
        flat_values = inputs.flat_values
        row_splits = inputs.row_splits

        # Process flat values
        processed_values = self._process_flat_values(flat_values)

        # Reconstruct ragged tensor
        return tf.RaggedTensor.from_row_splits(
            processed_values, row_splits, validate=False
        )

    def _process_dense_inputs(self, inputs):
        """Processes dense tensor inputs."""
        # Handle rank 1 inputs by adding a batch dimension
        if inputs.shape.rank == 1:
            inputs = tf.expand_dims(inputs, 0)

        # Process each sequence in the batch
        processed = tf.map_fn(
            self._process_sequence,
            inputs,
            fn_output_signature=tf.RaggedTensorSpec(
                shape=[None], dtype=inputs.dtype
            ),
        )

        # Convert back to dense if input was dense
        if inputs.shape.rank == 2:
            return processed.to_tensor(default_value="")
        return processed

    def _process_sequence(self, sequence):
        """Processes a single sequence."""
        # Get mask of tokens to keep
        keep_mask = self._get_keep_mask(sequence)

        # Apply max deletions if specified
        if self.max_deletions is not None:
            num_deletions = tf.reduce_sum(tf.cast(~keep_mask, tf.int32))
            if num_deletions > self.max_deletions:
                # Find indices to keep and randomly select max_deletions to undo
                deletion_indices = tf.where(~keep_mask)
                keep_indices = tf.random.shuffle(deletion_indices)[
                    : self.max_deletions
                ]
                updates = tf.ones(
                    (tf.shape(keep_indices)[0],), dtype=tf.bool
                )
                keep_mask = tf.tensor_scatter_nd_update(
                    keep_mask, keep_indices, updates
                )

        # Filter sequence based on keep mask
        return tf.boolean_mask(sequence, keep_mask)

    def _get_keep_mask(self, sequence):
        """Generates a mask indicating which tokens to keep."""
        # Start with all tokens kept
        keep_mask = tf.ones_like(sequence, dtype=tf.bool)

        # Generate random values for each token
        random_values = self._generator.uniform(tf.shape(sequence))

        # Apply rate to get initial deletion candidates
        delete_candidates = random_values < self.rate

        # Apply skip conditions if specified
        if self.skip_list is not None:
            in_skip_list = self.StaticHashTable.lookup(sequence)
            delete_candidates = tf.logical_and(
                delete_candidates, ~in_skip_list
            )
        elif self.skip_fn is not None:
            should_skip = self.skip_fn(sequence)
            delete_candidates = tf.logical_and(
                delete_candidates, ~should_skip
            )
        elif self.skip_py_fn is not None:
            # Use py_function for python skip function
            should_skip = tf.map_fn(
                lambda x: tf.py_function(
                    self.skip_py_fn, [x], tf.bool
                ),
                sequence,
                fn_output_signature=tf.bool,
            )
            delete_candidates = tf.logical_and(
                delete_candidates, ~should_skip
            )

        # Update keep mask
        keep_mask = tf.logical_not(delete_candidates)

        return keep_mask

    def _process_flat_values(self, flat_values):
        """Processes flat values from a ragged tensor."""
        # Get mask of tokens to keep
        keep_mask = self._get_keep_mask(flat_values)

        # Apply max deletions if specified
        if self.max_deletions is not None:
            num_deletions = tf.reduce_sum(tf.cast(~keep_mask, tf.int32))
            if num_deletions > self.max_deletions:
                # Find indices to keep and randomly select max_deletions to undo
                deletion_indices = tf.where(~keep_mask)
                keep_indices = tf.random.shuffle(deletion_indices)[
                    : self.max_deletions
                ]
                updates = tf.ones(
                    (tf.shape(keep_indices)[0],), dtype=tf.bool
                )
                keep_mask = tf.tensor_scatter_nd_update(
                    keep_mask, keep_indices, updates
                )

        # Filter sequence based on keep mask
        return tf.boolean_mask(flat_values, keep_mask)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "rate": self.rate,
                "max_deletions": self.max_deletions,
                "seed": self.seed,
                "skip_list": self.skip_list,
                "skip_fn": self.skip_fn,
                "skip_py_fn": self.skip_py_fn,
            }
        )
        return config
