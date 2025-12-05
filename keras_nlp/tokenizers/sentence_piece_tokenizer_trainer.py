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
"""Trainer for SentencePiece Tokenizer."""
import io

import tensorflow as tf

try:
    import sentencepiece as spm
except ImportError:
    spm = None


def compute_sentence_piece_proto(data, vocabulary_size, model_type=
    'unigram', proto_output_file=None, lowercase=False):
    """A utility to train a SentencePiece vocabulary.

    Trains a SentencePiece vocabulary from an input dataset or a list of
    filenames.

    If `data` is a list of filenames, the file format is required to be plain
    text files, and the text will be read in line by line during training.

    Args:
        data: A `tf.data.Dataset`, or a list of filenames.
        vocabulary_size: int. The maximum size of a vocabulary to be trained.
        model_type: str, defaults to `"unigram"`. The model algorithm must be one
            of `"unigram"`, `"bpe"`, `"word"` or `"char"`.
        proto_output_file: str, defaults to `None`. If provided it will be used
            as model_file which is passed to model_writer.
            If `None`, the model_file will be `io.BytesIO` object.
        lowercase: bool, defaults to `False`. If true, the input text will be
            lowercased before tokenization.

    Returns:
        A `bytes` object with a serialized SentencePiece proto or
        `None` if proto_output_file if provided.
    """
    if spm is None:
        raise ImportError(
            "Please install `sentencepiece` with `pip install sentencepiece` "
            "to use this function."
        )

    # Handle input data
    if isinstance(data, tf.data.Dataset):
        # For Dataset input, write to a temporary file
        input_file = "keras_nlp_tmp_input.txt"
        with open(input_file, "w", encoding="utf-8") as f:
            for text in data:
                if isinstance(text, tf.Tensor):
                    text = text.numpy().decode("utf-8")
                if lowercase:
                    text = text.lower()
                f.write(text + "\n")
        input_files = [input_file]
        cleanup = True
    else:
        # Assume it's a list of filenames
        input_files = data
        cleanup = False

    # Configure SentencePiece trainer
    trainer_spec = spm.SentencePieceTrainer.TrainerSpec(
        input=input_files,
        model_prefix="keras_nlp_spm",
        vocab_size=vocabulary_size,
        model_type=model_type,
        input_sentence_size=-1,  # Use all sentences
        character_coverage=0.9995,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
    )

    # Configure normalizer if lowercase is True
    normalizer_spec = spm.SentencePieceTrainer.NormalizerSpec()
    if lowercase:
        normalizer_spec = spm.SentencePieceTrainer.NormalizerSpec(
            name="nmt_nfkc_lower",
            normalization_rule_tsv="nmt_nfkc_lower"
        )

    # Train the model
    if proto_output_file is None:
        model_writer = io.BytesIO()
        spm.SentencePieceTrainer.train(
            trainer_spec=trainer_spec,
            normalizer_spec=normalizer_spec,
            model_writer=model_writer,
        )
        result = model_writer.getvalue()
    else:
        spm.SentencePieceTrainer.train(
            trainer_spec=trainer_spec,
            normalizer_spec=normalizer_spec,
            model_writer=proto_output_file,
        )
        result = None

    # Clean up temporary file if we created one
    if cleanup:
        import os
        os.remove(input_file)

    return result
