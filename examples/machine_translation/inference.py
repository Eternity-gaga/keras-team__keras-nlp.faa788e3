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
import numpy as np
import tensorflow as tf
from absl import app
from absl import flags
from absl import logging
from tensorflow import keras

# Import data module to include the customized serializable, required for
# loading tokenizer.
import examples.machine_translation.data  # noqa: F401.

FLAGS = flags.FLAGS

flags.DEFINE_integer(
    "sequence_length",
    20,
    "Input and output sequence length.",
)

flags.DEFINE_string(
    "saved_model_path",
    "saved_models/machine_translation_model",
    "The path to saved model",
)

flags.DEFINE_string("inputs", None, "The inputs to run machine translation on.")

EXAMPLES = [
    (
        "Tom doesn't listen to anyone.",
        "[start] Tomás no escucha a nadie. [end]",
    ),
    ("I got soaked to the skin.", "[start] Estoy chorreando. [end]"),
    ("I imagined that.", "[start] Me imaginé eso. [end]"),
    ("The baby is crying.", "[start] El bebé está llorando. [end]"),
    (
        "I've never felt so exhilarated.",
        "[start] Nunca me he sentido tan animado. [end]",
    ),
    (
        "Please forgive me for not having written sooner.",
        "[start] Perdóname por no haberte escrito antes, por favor. [end]",
    ),
    ("I expected more from you.", "[start] Esperaba más de vos. [end]"),
    ("I have a computer.", "[start] Tengo un computador. [end]"),
    ("Dinner's ready!", "[start] ¡La cena está lista! [end]"),
    ("Let me finish.", "[start] Déjame terminar. [end]"),
]


def decode_sequence(input_sentence, model, max_sequence_length, lookup_table):
    """Decode an input sequence into a target sequence using the provided model.
    
    Args:
        input_sentence: Input sentence string to translate.
        model: The trained translation model.
        max_sequence_length: Maximum length of the output sequence.
        lookup_table: Dictionary mapping token indices to tokens.
    
    Returns:
        The translated sentence as a string.
    """
    # Tokenize the input sentence
    encoder_input = model.encoder_tokenizer([input_sentence])
    
    # Initialize decoder input with start token
    start_token_index = model.decoder_tokenizer.word_index["[start]"]
    decoder_input = tf.convert_to_tensor([[start_token_index]])
    
    # Initialize output sequence
    output_sequence = []
    
    for _ in range(max_sequence_length):
        # Get predictions
        predictions = model([encoder_input, decoder_input], training=False)
        
        # Get the predicted token (greedy decoding)
        predicted_token_index = tf.argmax(predictions[0, -1, :]).numpy()
        output_sequence.append(predicted_token_index)
        
        # Stop if we predict the end token
        if predicted_token_index == model.decoder_tokenizer.word_index["[end]"]:
            break
            
        # Update decoder input with the predicted token
        decoder_input = tf.concat(
            [decoder_input, [[predicted_token_index]]], axis=-1
        )
    
    # Convert token indices to text
    translated_tokens = [lookup_table[int(i)] for i in output_sequence]
    translated_sentence = " ".join(translated_tokens)
    
    return translated_sentence


def main(_):
    loaded_model = keras.models.load_model(FLAGS.saved_model_path)

    decoder_tokenizer = loaded_model.decoder_tokenizer
    vocab = decoder_tokenizer.get_vocabulary()
    index_lookup_table = dict(zip(range(len(vocab)), vocab))

    if FLAGS.inputs is not None:
        # Run inference on user-specified sentence.
        translated = decode_sequence(
            FLAGS.inputs,
            loaded_model,
            FLAGS.sequence_length,
            index_lookup_table,
        )
        logging.info(f"Translated results: {translated}")

    else:
        translated = []
        for example in EXAMPLES:
            translated.append(
                decode_sequence(
                    example[0],
                    loaded_model,
                    FLAGS.sequence_length,
                    index_lookup_table,
                )
            )

        for i in range(len(EXAMPLES)):
            print("ENGLISH SENTENCE: ", EXAMPLES[i][0])
            print("MACHINE TRANSLATED RESULT: ", translated[i])
            print("GOLDEN: ", EXAMPLES[i][1])


if __name__ == "__main__":
    app.run(main)
