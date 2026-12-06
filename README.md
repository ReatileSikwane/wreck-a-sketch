Wreck-A-Sketch

An Etch A Sketch inspired drawing game in which a small neural network tries to guess your doodle while you draw it. You get 20 seconds to sketch a prompt such as "house" or "umbrella". The model guesses after every stroke, and the round ends the moment it recognises your drawing.

Live demo: https://wreck-a-sketch.streamlit.app
Free Streamlit Community Cloud apps are put to sleep after a period without visitors. If you see a "wake up" button, press it and give the app a minute to start.

<!-- Add your own screenshots to a docs/ folder, then remove this comment and use: ![Start screen](docs/start-screen.png) ![A round in progress](docs/gameplay.png) -->
Why I built it

I wanted a project that covers the whole path from raw data to a deployed product, and not only a notebook with a good accuracy number. It includes a data pipeline, a compact CNN trained from scratch, an honest evaluation, a preprocessing module shared between training-time assumptions and the live app, and a deployed interface that a stranger can play. The interesting engineering problem turned out to be domain shift: the model is trained on tidy dataset bitmaps but has to judge messy drawings made with a mouse or a finger.

Results at a glance
Measure	Value
Classes	20
Validation accuracy (24,000 clean images)	95.5%
Parameters	587,188
Weights file	2.37 MB
CPU latency for one 28x28 image, 1 thread	2.5 ms median, 3.4 ms at the 95th percentile
CPU latency, 4 threads	1.8 ms median
Whole prediction per stroke in the app (preprocessing plus model)	roughly 17 ms
Training	12 epochs, about 80 minutes on a laptop CPU
Hand-drawn sanity check	11 of 11 correct as the top guess

Two cautions about these numbers. The validation set consists of clean Quick, Draw! drawings, so 95.5% is optimistic for real sketches made in a browser. The hand-drawn check uses only 11 drawings made by me, which is enough to confirm the pipeline works but not enough to estimate real-world accuracy. Per-class results and the mistakes the model makes are described below.

How it works
Data

The data comes from Google's Quick, Draw! dataset, using the 28x28 grayscale bitmap version. I chose 20 categories that look different from one another, so that the errors reflect the model and not near-duplicate classes: airplane, apple, bicycle, car, cat, clock, cup, door, envelope, eye, fish, flower, house, moon, mountain, pizza, star, sun, tree and umbrella. I sampled 8,000 drawings per class and made a stratified 85/15 split, which gives 136,000 training images and 24,000 validation images with every class perfectly balanced in both.

Sample drawings from each class

Model

The network has three convolutional blocks with 32, 64 and 128 channels. Each block has two 3x3 convolutions with batch normalisation and ReLU, followed by 2x2 max pooling. The result is flattened into a dropout layer, a 256 unit hidden layer and a 20 way output. It is trained from scratch with no pretrained weights.

Training

Training uses AdamW with a one-cycle learning rate schedule peaking at 0.002, label smoothing of 0.1, a batch size of 256 and 12 epochs. The saved weights are the epoch with the best validation accuracy (epoch 10, 95.50%). Label smoothing keeps the model from becoming overconfident, which makes the probability bars in the game more honest.

The domain shift problem

The training images are centred, scaled so that the longest side of the drawing is 26 pixels, white strokes on a black background, with strokes about two pixels thick. A browser canvas is nothing like that: dark strokes on a light background, drawn anywhere on the canvas, at any size, with any pen thickness. A model that scores 95% on the dataset can fail badly on raw canvas pixels. I handled this in three ways.

Augmentation during training. Each training batch is randomly rotated by up to 15 degrees, scaled between 80% and 120%, shifted by up to 12% of the image, and has its strokes thickened with a probability of 30%. The transformations run on whole batches with PyTorch's affine grid functions, which is much faster on a CPU than transforming images one at a time. Validation images are never augmented, so scores stay comparable between runs.

Augmentation preview, original on the top row

One shared preprocessing module. src/preprocess.py turns a raw canvas image into exactly what the model saw in training. It composites the RGBA canvas onto white (so a transparent background cannot be mistaken for ink), converts to grayscale, inverts so strokes are white on black, finds the bounding box of the ink and crops to it, resizes so the longest side is 26 pixels while preserving the aspect ratio, stretches the brightness so the brightest pixel is 255, centres the result on a 28x28 frame and scales to the range 0 to 1. The same function is used by the app and by the check scripts.

Measuring instead of guessing. I first guessed that drawings should be scaled to 24 pixels. Measuring the training data showed that the longest side is 26 pixels for essentially every image, so I changed the constant. I then ran a size sweep over 22, 24, 26 and 28 pixels on my own drawings. A size of 22 was clearly worse, 24 to 28 were roughly equal, and one drawing was unstable across sizes, so I kept 26 because it matches the measured training data. The scripts for these checks are src/check_preprocess.py and src/sweep_size.py.

What the model receives from my own drawings

Evaluation and limitations

The easiest classes were bicycle (98.8%) and house (98.0%). The hardest were moon (90.2%) and flower (93.2%). The most common mistakes are visually plausible: flower mistaken for tree, moon for pizza, and door for cup, each at roughly 3 to 4% of that class's validation images. Round outlines, boxes and blobs on a stem look alike at 28x28 pixels, and a plain circle in particular can be a moon, a clock, an apple or a pizza.

Validation confusion matrix

Known limitations:

The model is closed-set. It must spread 100% of its confidence over the 20 classes, so a meaningless scribble can still be labelled confidently. In my testing a scribble was called a house with 60% confidence. The game only awards a win when the top guess matches the prompt with at least 50% confidence, and it shows a "can't tell yet" message below 40%, but a threshold cannot fully fix this.
Small changes in drawing size can flip predictions for drawings near a class boundary. One of my test drawings ranged from 82% to 23% confidence across a 2 pixel size change.
The canvas has a fixed size, so the interface is designed for desktop screens.
No real finger sketches from a phone were collected, so touch performance is untested.

Ideas for next steps: average predictions over a few scales at inference time, per-class win thresholds, a responsive layout for phones, and collecting real in-app drawings, with permission, to measure accuracy in the setting where the model is actually used.

The game and the app

A round lasts 20 seconds. The app shows the prompt, runs the model after each finished stroke, and ends the round with "That's a house!" when the model's top guess matches the prompt with at least 50% confidence. A win scores 100 points plus 10 per second remaining. After a round the frame shakes and the drawing dissolves, like shaking the toy clear, before the next prompt. An optional "Under the Hood" panel shows the top three guesses, a chart of the model's confidence after each stroke, the exact 28x28 image and tensor the model received, and timings.

A few engineering decisions that may be worth discussing:

Timer. Streamlit has no background clock, so a one second fragment acts as the authoritative server clock and ends rounds at zero. The smooth countdown bar is a CSS animation in the browser. An earlier version re-sent the elapsed time on every rerun, which made the bar run ahead of the real clock, and the fix was to keep the bar's HTML identical for the whole round.
The Etch A Sketch look is cosmetic. The grain, glare and frame are CSS drawn over the canvas with pointer events disabled. The model reads the canvas's own pixel data, so the decoration cannot change what it sees.
Model loading. The model is loaded once with st.cache_resource and always put in evaluation mode, because dropout and batch normalisation behave differently during training and inference.
Deployment size. The requirements use PyTorch's CPU-only wheel, because the default Linux wheel pulls in several gigabytes of GPU libraries that the app never uses.
Run it locally

Developed on Python 3.14. The pinned packages should work on Python 3.12 or newer.

bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
Retrain the model

Training needs the extra tools in requirements-train.txt. The data download is a few gigabytes, but only 160,000 images are kept.

bash
pip install -r requirements-train.txt
python -m src.data                  # download, subsample and split the data
python -m src.train --preview       # look at the augmentation first
python -m src.train                 # train (about 80 minutes on a laptop CPU)
python -m src.evaluate              # confusion matrix, per-class accuracy, latency
python -m src.check_preprocess      # run the preprocessing on test_drawings/
Repository layout
text
app.py                  Streamlit game
src/model.py            the CNN
src/preprocess.py       canvas image to model input
src/train.py            training loop and augmentation
src/evaluate.py         evaluation, confusion matrix, latency benchmark
src/data.py             dataset download, subsampling and splitting
src/theme.py            styling for the Etch A Sketch look
src/check_preprocess.py checks preprocessing on real drawings
src/sweep_size.py       sensitivity of predictions to drawing size
artifacts/              weights, labels, metrics and figures
test_drawings/          my own drawings used for sanity checks
requirements.txt        what the deployed app needs
requirements-train.txt  extra packages for training and evaluation
Credits

The drawings come from Google's Quick, Draw! dataset, released under the Creative Commons Attribution 4.0 license. The visual style is an independent, non-commercial homage to the Etch A Sketch toy, and this project is not affiliated with or endorsed by its makers.

Built by Reatile Sikwane, a second-year Software Engineering student at Eduvos. GitHub: @ReatileSikwane
