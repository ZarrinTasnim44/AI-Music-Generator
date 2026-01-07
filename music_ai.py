from music21 import converter, instrument, note, chord
import os
import numpy as np

from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.utils import to_categorical


notes = []

for file in os.listdir():
    if file.endswith(".mid"):
        print("Reading:", file)
        midi = converter.parse(file)

        parts = instrument.partitionByInstrument(midi)
        if parts:
            elements = parts.parts[0].recurse()
        else:
            elements = midi.flat.notes

        for element in elements:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                notes.append('.'.join(str(n) for n in element.normalOrder))

print("Total notes extracted:", len(notes))


sequence_length = 100

# Get unique notes
pitch_names = sorted(set(notes))
n_vocab = len(pitch_names)

# Map notes to integers
note_to_int = {note: number for number, note in enumerate(pitch_names)}

network_input = []
network_output = []

# Create sequences
for i in range(0, len(notes) - sequence_length):
    seq_in = notes[i:i + sequence_length]
    seq_out = notes[i + sequence_length]

    network_input.append([note_to_int[n] for n in seq_in])
    network_output.append(note_to_int[seq_out])

# Reshape and normalize
network_input = np.reshape(
    network_input,
    (len(network_input), sequence_length, 1)
)
network_input = network_input / float(n_vocab)

print("Preprocessing completed")
print("Input shape:", network_input.shape)
network_output = to_categorical(network_output)
# Build the LSTM model
model = Sequential()

model.add(
    LSTM(
        256,
        input_shape=(network_input.shape[1], network_input.shape[2]),
        return_sequences=True
    )
)
model.add(Dropout(0.3))

model.add(LSTM(256))
model.add(Dropout(0.3))

model.add(Dense(n_vocab, activation="softmax"))

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam"
)

print("Model built successfully")

# Train the model
model.fit(
    network_input,
    network_output,
    epochs=10,
    batch_size=64
)

from music21 import stream
import random

# Pick a random starting point
start = random.randint(0, len(network_input) - 1)
pattern = network_input[start]

prediction_output = []

# Generate 100 new notes
for _ in range(100):
    prediction = model.predict(
        pattern.reshape(1, pattern.shape[0], pattern.shape[1]),
        verbose=0
    )

    index = np.argmax(prediction)
    result = pitch_names[index]
    prediction_output.append(result)

    pattern = np.append(
        pattern,
        [[index / float(n_vocab)]],
        axis=0
    )
    pattern = pattern[1:]

# Convert predictions to MIDI
output_notes = []

for pattern in prediction_output:
    if "." in pattern:
        notes_in_chord = pattern.split(".")
        chord_notes = [note.Note(int(n)) for n in notes_in_chord]
        output_notes.append(chord.Chord(chord_notes))
    else:
        output_notes.append(note.Note(pattern))

midi_stream = stream.Stream(output_notes)
midi_stream.write("midi", fp="generated_music.mid")

print("🎵 AI music generated: generated_music.mid")
