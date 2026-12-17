// Build the final report as a Word document (report/report.docx) from the
// figures in report/figures/. Run from the project root:  node report/make_docx.js
// Text markup: **bold**, *italic*, `code`, x_{sub}, x^{sup}, {fig:key} / {tab:key} / {sec:key}.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  WidthType, BorderStyle, AlignmentType, HeadingLevel, ShadingType, LevelFormat,
  TableOfContents, PageBreak, Footer, PageNumber, VerticalAlign,
} = require("docx");

const FIG = path.join(__dirname, "figures");
const OUT = path.join(__dirname, "report.docx");
const PAGE_W = 11906, MARGIN = 1247;           // A4, 2.2 cm margins (DXA)
const TEXT_W = PAGE_W - 2 * MARGIN;            // 9412 DXA
const TEXT_PX = Math.round(TEXT_W / 15);       // image width budget at 96 dpi
const FONT = "Calibri";

// ---------------------------------------------------------------------------
// Report content. Each block: [kind, ...args]
// ---------------------------------------------------------------------------
const CONTENT = [
  ["h1", "Introduction", "intro"],
  ["p", "The project builds one visual encoder and reuses it for three tasks: (1) image classification, (2) colorization of grayscale images and (3) caption generation. Milestone 1 covered the data and the first classifiers; Milestone 2 reduced their overfitting with a stronger encoder and added colorization and captioning. This report covers both, with two questions throughout: why each model is built the way it is, and why it scores what it scores."],
  ["p", "**Dataset choice.** We use the default dataset, CUB-200-2011 [1] with the captions of Reed et al. [2], loaded from Hugging Face (`Multimodal-Fatima/CUB_train` and `CUB_test`). It fits all three tasks: every image has a species label (classification), the photos are of good quality and can be turned into grayscale/colour pairs (colorization), and every image has ten human-written descriptions (captioning). At about 1.1 GB it also fits the free Kaggle T4 GPU we trained on."],
  ["p", "**Why it is hard.** CUB is a *fine-grained* benchmark: 200 species, many of which differ only in small details (a wing bar, the colour of a crown), with only about 30 training images per species. This makes it a good test of how much a model can learn from little data, and of the value of transfer learning."],
  ["p", "**Code.** All final code is pure Python under `src/` and is run through one command-line interface (`python -m src.cli`) with the sub-commands `train`, `evaluate`, `predict`, `tune`, `explain`, `compare` and `analyze`. Data, models, training, evaluation and visualization live in separate modules; models are created by a registry (`src/models/factory.py`), so the trainer never names a specific architecture. The exact commands are in the `README.md`."],

  ["h1", "Data: Analysis, Cleaning and Preprocessing", "data"],
  ["h2", "Overview"],
  ["table", "data", "Dataset overview (computed by `src/visualization/eda_plots.py` and `eda_extra.py`).",
    ["", "Train", "Test"],
    [["Images", "5,994", "5,794"],
     ["Classes", "200", "200"],
     ["Images per class (min / mean / max)", "29 / 29.97 / 30", "11 / 28.97 / 30"],
     ["Grayscale images (mode L)", "4", "4"],
     ["Corrupted / unreadable images", "0", "0"],
     ["Median image size (W × H)", "500 × 375", "500 × 375"],
     ["Captions per image", "10 (all)", "10 (all)"],
     ["Caption length in words (mean / median / max)", "15.2 / 14 / 65", "15.2 / 14 / 62"]],
    [5212, 2100, 2100]],
  ["fig", "samples", "samples_train.jpg", 0.95, "Training samples with their species labels."],

  ["h2", "Class distribution"],
  ["p", "The training split is almost perfectly balanced: 194 species have 30 images and 6 have 29 ({fig:classdist}). The test split is less even (11 to 30 images per class, 52 classes below 30), but no class is missing. Because the training classes are balanced we use plain cross-entropy without class weights, and we report *macro*-averaged precision, recall and F1 so that every species counts equally in the evaluation."],
  ["fig2", "classdist", [["class_dist_train.png", "Train."], ["class_dist_test.png", "Test."]], "Number of images per class (histogram over the 200 classes)."],

  ["h2", "Image sizes and quality"],
  ["p", "Images are at most 500 pixels on their longer side; the median is 500×375 (aspect ratio 1.33), and the smallest is about 120 pixels on each side ({fig:imgstats}). Since the models use 128 or 224 pixel crops, every image has enough resolution. All 11,788 images decode without errors. Eight images (four per split) are grayscale; the dataset class converts every image to RGB, which handles them without dropping data."],
  ["p", "We also measured brightness, contrast and sharpness (variance of the Laplacian) for every image ({fig:quality}). The distributions are wide but contain no unusable outliers. The eight “blurriest” images ({fig:blur}) are birds in flight or slightly out of focus, but several are sharp birds against plain sky or water: the Laplacian measures texture, so smooth backgrounds also score as blurry. All of these are realistic inputs, so we keep them."],
  ["fig", "imgstats", "image_stats_train.png", 0.8, "Image width vs. height and aspect ratio (train)."],
  ["fig", "quality", "quality_train.png", 1.0, "Brightness, contrast and blur (Laplacian variance) of the training images; the last bin of each histogram collects values above the 99th percentile."],
  ["fig", "blur", "blurriest_train.jpg", 0.75, "The eight blurriest training images."],

  ["h2", "Duplicates and train/test leakage"],
  ["p", "We hashed every image twice: an exact MD5 hash of the pixels and a 64-bit perceptual difference hash (dHash) that survives resizing and re-compression. We found one near-duplicate pair across the splits: test image 661 matches training image 774. We confirmed it visually and removed the test image, so the test set we report on has **5,793** images. Leaving it in would leak a training image into the test score."],

  ["h2", "Caption analysis"],
  ["p", "The `description` field holds the ten captions of an image as one string separated by newlines. Our findings on the training split (59,940 captions):"],
  ["ul", [
    "Every image has exactly ten captions.",
    "Captions are short: 15.2 words on average, 95% have at most 24 words ({fig:captions}, left). A few outliers are 1–2 words long (27 captions) or longer than 40 words (106 captions).",
    "The raw vocabulary has 4,077 words, of which 1,875 occur only once. Many of these rare words are typos: 989 rare words have a close match among the common words (e.g. *agrayish* vs. *grayish*).",
    "27 captions contain non-ASCII characters (mostly typographic quotes and accents).",
    "9,463 captions are exact duplicates of another caption, such as generic descriptions (“this bird is black”) written for several birds.",
    "After function words, the most frequent words are colours and body parts (*black*, *white*, *brown*, *beak*, *belly*, *wings*, *yellow*; {fig:captions}, right), which shows that captions describe exactly the visual cues a classifier needs.",
  ]],
  ["fig2", "captions", [["caption_len_train.png", "Caption length in words."], ["top_words_train.png", "Most frequent words."]], "Caption statistics (train)."],

  ["h2", "Caption cleaning"],
  ["p", "Captions are cleaned in `src/data/preprocessing.py` and `src/data/captions.py`:"],
  ["ol", [
    "Split the description on newlines into ten captions.",
    "Replace non-ASCII characters with spaces (replacing instead of deleting avoids gluing two words together), lower-case, keep only letters, digits and basic punctuation, collapse repeated whitespace.",
    "Drop captions shorter than 3 or longer than 40 words: they are either uninformative or rambling outliers. This removes 111 of 59,940 training captions (0.19%).",
    "Tokenize into words and build the vocabulary on the *training split only* (no validation or test words), keeping words seen at least 5 times. Rarer words, mostly typos, map to `<unk>`.",
  ]],
  ["p", "The resulting vocabulary has 1,127 tokens (including `<pad>`, `<start>`, `<end>`, `<unk>`), and only 0.53% of training words become `<unk>`. Exact duplicate captions are kept: each one is a valid description of its own image. They are used by the captioning model ({sec:models})."],

  ["h2", "Train / validation / test split"],
  ["p", "The official training split is divided into training (80%) and validation (20%) with a stratified split (scikit-learn, seed 42), so every species keeps its proportion: **4,795 training and 1,199 validation images**. The validation set chooses the best epoch and the hyperparameters; the test set (5,793 images) is used only once per final model. A fingerprint of the validation indices is printed by `python -m src.check_env` so all team members can confirm they use identical splits."],

  ["h2", "Normalization and augmentation"],
  ["p", "Images are normalized with the ImageNet mean and standard deviation. The pretrained ResNet requires these statistics, and we use the same ones for the scratch model so both see identical inputs."],
  ["p", "The training augmentation (`src/data/transforms.py`, {fig:aug}) is designed around what does *not* change a bird's species:"],
  ["ul", [
    "**RandomResizedCrop** (scale 0.6–1.0): birds appear at different sizes and positions; the minimum scale of 0.6 keeps most of the bird in view so the label stays correct.",
    "**Horizontal flip**: a bird facing left is the same species. Vertical flips and large rotations are not used because birds are almost always upright.",
    "**Colour jitter** on brightness and contrast (0.2) and a little saturation (0.1): covers different lighting. **Hue is not changed**, because colour is one of the most important cues for telling species apart (e.g. Blue Grosbeak vs. Indigo Bunting).",
  ]],
  ["p", "Validation and test images are resized to 1.15× the crop size and centre-cropped, with no randomness."],
  ["fig", "aug", "augmentation_examples.jpg", 0.75, "Four random augmentations of each of four training images."],

  ["p", "This light policy was used in Milestone 1. Milestone 2 uses the stronger policy of {tab:recipe}, built on the same principles."],
  ["h2", "Data for colorization and captioning"],
  ["p", "**Colorization pairs.** Each photo is converted to the Lab colour space. The lightness channel L is the grayscale input, and the colour channels a and b are the target, so every photo gives a perfectly aligned pair for free. Training uses random crops (50–100% of the image) and flips, but no colour changes."],
  ["p", "**Captioning batches.** All ten captions of an image are used together, so the frozen encoder runs once per image instead of ten times. Captions are cut at 40 tokens. All three tasks use the same train, validation and test images, so the encoder has never seen the test images of any task."],

  ["h1", "Model Architectures and Why They Are Built This Way", "models"],
  ["p", "This section describes every model and, for each design decision, the alternative we rejected and why. Reasons that we measured point to the result; reasons that rest on the literature or on an argument are stated as such."],
  ["h2", "One encoder, three tasks"],
  ["fig", "arch_overview", "arch_overview.png", 0.85, "The whole system. The encoder (blue) is trained once for classification and reused; each task adds its own head (orange)."],
  ["p", "Every model is an *encoder* that turns an image into a grid of features, plus a task-specific *head*. Encoders share one interface in code: a list of stages, the channels after each stage, and a method that returns the feature map after every stage. This is why one trainer, one Grad-CAM implementation, one U-Net and one caption model work with the scratch CNN, ResNet, ConvNeXt and RegNet without changes."],
  ["p", "**Why train the encoder on classification first?** Species labels force the features to capture plumage, bill shape and markings. These are the properties that decide a bird's colours and that people mention in captions, so the other two tasks start from relevant features."],
  ["p", "**Why only CNN encoders and no Vision Transformer?** Two of the three tasks need feature maps at several resolutions: the U-Net takes a skip connection from every stage. A CNN provides them naturally, while a plain ViT keeps one resolution throughout. CNNs also build in locality and translation equivariance, which helps when there are only 24 training images per class. ViTs can score higher on CUB ({tab:literature}), so this is a choice for the system as a whole, not a claim that CNNs are better classifiers."],

  ["h2", "Scratch CNN"],
  ["fig", "arch_scratch", "arch_scratch.png", 1.0, "Scratch CNN: channels × resolution after each block, for a 128-pixel input."],
  ["table", "why_scratch", "Design decisions of the scratch CNN (`src/models/scratch_cnn.py`, 4.82 M parameters).",
    ["Decision", "Why this", "Why not the alternative"],
    [["Five blocks", "Each block halves the resolution. After the two convolutions of block 5, one feature sees 140 pixels, more than the 128-pixel input.", "With four blocks a feature sees at most 76 pixels, so no feature could see a whole bird that fills the photo."],
     ["Two 3×3 convolutions per block", "Together they see 5×5 pixels with two non-linearities.", "One 5×5 convolution costs 25 weights per channel pair instead of 18 and has only one non-linearity."],
     ["Widths 32 → 512", "Doubling channels while halving resolution trades position for meaning at a steady cost per block.", "A constant width would either waste compute on early layers or leave too few channels for 200 classes."],
     ["Batch normalization", "Keeps activations in a stable range, so ten layers train from random weights at a useful learning rate.", "Without it, training from scratch is slow and very sensitive to initialization."],
     ["Global average pooling", "The head has 0.10 M weights and does not care where the bird is.", "Flattening the 512×4×4 map would need 1.64 M weights in the head alone: 16 times more to overfit with."],
     ["128-pixel input", "Four times fewer pixels than 256, so the 21 tuning trials were affordable.", "A larger input shows more detail but costs more; this is a trade-off, and one reason the model stays behind."]],
    [1912, 3850, 3650]],

  ["h2", "Pretrained encoders: from ResNet-18 to RegNet"],
  ["p", "We moved through three pretrained encoders, each chosen to fix a limit of the one before."],
  ["table", "encoders", "The four classifiers. Parameters, compute and feature maps are measured on our models; GMACs are billions of multiply-adds for one image at the input size used.",
    ["", "Scratch CNN", "ResNet-18", "ConvNeXt-Tiny", "RegNetY-16GF"],
    [["Input (px)", "128", "224", "448", "384"],
     ["Parameters", "4.8 M", "11.3 M", "28.0 M", "81.2 M"],
     ["GMACs per image", "1.1", "1.8", "17.8", "46.7"],
     ["Final feature map", "512 × 4 × 4", "512 × 7 × 7", "768 × 14 × 14", "3024 × 12 × 12"],
     ["Building block", "two 3×3 conv", "residual, two 3×3 conv", "7×7 depthwise conv, inverted bottleneck", "bottleneck, grouped 3×3 conv, channel attention"],
     ["Pretraining", "none", "ImageNet, 1.3 M images", "ImageNet, 1.3 M images", "3.6 B Instagram images, then ImageNet"]],
    [1712, 1500, 1800, 2100, 2300]],
  ["ul", [
    "**ResNet-18 [3]** was the first step because its skip connections (output = input + correction) keep gradients flowing through many layers, and because it is small and fast: the cheapest fair test of *transfer vs. scratch*. Its limits are that it sees 224 pixels, where an eye ring is only a few pixels wide, and that its 512 final channels have to separate 200 species.",
    "**ConvNeXt-Tiny [16]** keeps the CNN structure but borrows from Transformers: large 7×7 depthwise convolutions (a wide view at low cost), an inverted bottleneck, LayerNorm and GELU. LayerNorm does not depend on the batch, which matters because 448-pixel images only allow small batches. We chose it over ResNet-50, which has about the same parameters and compute, because its ImageNet accuracy is higher. A ResNet-50 configuration is in the repository but was not trained, so we make no claim about it on CUB.",
    "**RegNetY-16GF [17]** comes from a family whose widths and depths follow a simple rule found by analysing many networks. The “Y” variants add squeeze-and-excitation [29]: each block looks at the whole feature map and re-weights its channels, so a channel such as “yellow throat” can be amplified when it matters. The main reason we chose it is its weights: SWAG [18] pretrains on 3.6 billion Instagram images with their hashtags, about 2,800 times more images than ImageNet. Its drawback is cost: 2.6 times the compute of ConvNeXt-Tiny per image and 2.9 times the parameters.",
  ]],
  ["p", "**Fine-tuning setup.** In all pretrained models the encoder's learning rate is 5 to 10 times lower than the head's, so the random head learns quickly while pretrained features change slowly. A warm-up protects the pretrained weights from the large gradients of the first steps. In RegNet only the stem (its first convolution, generic edges and colours) is frozen."],

  ["h2", "The recipe against overfitting"],
  ["p", "The teaching assistant's main criticism of Milestone 1 was overfitting. We looked at *how* our models memorised and added one countermeasure per route:"],
  ["table", "recipe", "Milestone 2 regularization and the problem each part addresses.",
    ["Technique", "Problem it addresses"],
    [["Crops down to 25% of the image, TrivialAugment [24], small rotations", "The model saw nearly the same 24 photos per species every epoch. Now it must recognise partial and distorted views."],
     ["Random erasing [25]", "Relying on one mark, such as the head. A random patch is hidden, so other parts must be used too."],
     ["MixUp [22] and CutMix [23], on half of the batches", "Memorising single images. Blended images with blended labels never repeat."],
     ["Dropout 0.3–0.5, weight decay 0.05, label smoothing 0.1", "Over-confident outputs and large weights."],
     ["Stochastic depth 0.2 (ConvNeXt only)", "Deep blocks that only work together. Blocks are skipped at random while training."],
     ["Average of the weights (EMA)", "Noise of the last training steps. The averaged weights are the ones we validate and keep."],
     ["Early stopping", "Training past the best validation epoch."]],
    [4300, 5112]],
  ["p", "**What we left out on purpose.** Hue is never changed, because colour separates species (Blue Grosbeak vs. Indigo Bunting), and images are never flipped vertically. Half of the batches stay unmixed so the model also sees real birds."],

  ["h2", "Colorization: a U-Net on the encoder", "unet"],
  ["fig", "arch_unet", "arch_unet.png", 0.72, "Colorization U-Net with the RegNet encoder at 224 pixels. With ConvNeXt there is no stem level: its first skip is at 56×56."],
  ["table", "why_unet", "Design decisions of the colorization model (`src/models/colorization.py`).",
    ["Decision", "Why this", "Why not the alternative"],
    [["Lab colour space, predict only a/b", "The gray photo *is* the L channel, so structure and brightness are exact by construction and the model only learns colour.", "Predicting RGB makes the model redraw the whole photo, and any blur it adds is an error."],
     ["U-Net [19] with skips", "The 7×7 map knows *what* the bird is, early stages know *where* edges are. Skips combine both, so colour stops at the feathers.", "A plain encoder–decoder must rebuild edges from 7×7 cells, which makes colours bleed."],
     ["Full-resolution L skip at the end", "The first encoder stage already works at half or quarter resolution; this skip restores pixel-level edges.", "Without it the finest edge information is lost."],
     ["Bilinear upsampling + convolution", "Smooth enlargement, then learned refinement.", "Transposed convolutions can leave checkerboard patterns [30], which are very visible in flat sky."],
     ["Smooth L1 loss", "Less pull towards the average colour than squared error.", "Squared error answers “red or brown?” with the mean of both: a grayish brown."],
     ["tanh output", "Bounds a/b to the valid range.", "An unbounded output can produce impossible colours."],
     ["Decoder first (3 epochs), then everything", "Random decoder gradients would damage the Task 1 features.", "Training everything from step 1 risks losing the reason for reusing the encoder."]],
    [2112, 3750, 3550]],
  ["p", "The same gray image is copied to three channels, because the encoder expects three. The decoder is small (8.5 M parameters with RegNet, 3.7 M with ConvNeXt) since most of the knowledge is already in the encoder. No colour augmentation is used here: it would change the correct answer."],

  ["h2", "Captioning: a Transformer decoder on frozen features", "captioner"],
  ["fig", "arch_captioner", "arch_captioner.png", 1.0, "Captioning model. Only the orange parts are trained."],
  ["table", "why_caption", "Design decisions of the captioning model (`src/models/captioning.py`).",
    ["Decision", "Why this", "Why not the alternative"],
    [["49 visual tokens (7×7 grid)", "When writing “red crown” the decoder can attend to the head, and to the belly for the next words, as in Show, Attend and Tell [21].", "One pooled vector mixes crown, belly and background before the decoder sees them."],
     ["Transformer decoder [20]", "Every word attends directly to all earlier words and all image regions, and training is parallel over the sentence.", "An LSTM passes everything through one state, step by step. With captions of 15 words it could also work; we did not train one, so this is an argument and not a measurement."],
     ["3 layers, width 512", "12.6 M parameters for about 48,000 training captions with a 1,127-word vocabulary.", "The original 6 layers would double that on simple, short sentences and overfit sooner."],
     ["Tied input and output embeddings [28]", "One vector per word for reading and writing: 0.58 M parameters instead of 1.15 M, and rare words are learned from both sides.", "Two separate tables, each with fewer updates per word."],
     ["Frozen encoder", "Required by the brief. It also keeps captioning cheap: 14.8 M of the 95.4 M parameters train.", "Fine-tuning could adapt the features to language, at the risk of overfitting."],
     ["Teacher forcing in training, beam search 3 in use", "Training on the true previous words is fast and stable. Beam search keeps three candidate sentences instead of committing to each best word.", "Greedy decoding can pick a word that leads to a poor sentence."],
     ["Repeated three-word phrases are blocked", "Stops loops such as “has a black and has a black”.", "Without it, likely phrases repeat."]],
    [2112, 3800, 3500]],

  ["h2", "Training setup"],
  ["p", "All models are implemented in PyTorch [14] and trained with AdamW [6], a cosine learning-rate schedule [7] and mixed precision. The checkpoint with the best validation score is kept: accuracy for classification, PSNR for colorization, BLEU-4 for captioning. All runs use seed 42 and were trained on a Kaggle NVIDIA T4. Configurations are YAML files in `configs/`."],
  ["table", "configs", "Training configurations of the classification models.",
    ["Model", "Input", "Batch", "LR (head / encoder)", "Weight decay", "Epochs", "Recipe"],
    [["Scratch CNN (tuned)", "128", "64", "0.0003 / 0.0003", "0.005", "60", "M1"],
     ["ResNet-18 frozen", "224", "32", "0.001 / —", "0.0001", "15", "M1"],
     ["ResNet-18 fine-tuned", "224", "32", "0.001 / 0.0001", "0.0001", "15", "M1"],
     ["Scratch CNN", "128", "64", "0.0003 / 0.0003", "0.05", "120", "M2"],
     ["ResNet-18", "224", "32", "0.001 / 0.0001", "0.05", "30", "M2"],
     ["ConvNeXt-Tiny", "448", "24", "0.0005 / 0.0001", "0.05", "30", "M2"],
     ["RegNetY-16GF", "384", "16", "0.0005 / 0.00005", "0.05", "20", "M2"]],
    [2412, 800, 800, 2100, 1300, 900, 1100]],
  ["table", "configs2", "Training configurations of the colorization and captioning models (the same for both encoders).",
    ["Task", "Input", "Batch", "Learning rate", "Epochs (max)", "Early stopping", "Loss"],
    [["Colorization", "224", "32", "0.001 decoder, 0.0001 encoder", "30", "8 epochs", "Smooth L1 on a/b"],
     ["Captioning", "224", "32 images", "0.0003", "25", "5 epochs", "Cross-entropy, smoothing 0.1"]],
    [1412, 800, 1100, 2100, 1200, 1300, 1500]],

  ["h1", "Experiments", "experiments"],
  ["p", "{tab:runs} lists the Milestone 1 runs, and {fig:valcurves} compares their validation curves. Milestone 2 follows in {tab:runs2}."],
  ["table", "runs", "Milestone 1 classification runs. “Gap” is training minus validation accuracy at the best epoch. Training accuracy here is measured on augmented images, so it understates memorisation; {tab:runs2} repeats the gap on clean images.",
    ["Run", "Best epoch", "Val acc.", "Val top-5", "Val F1", "Train acc.", "Gap", "Minutes"],
    [["Scratch CNN (default)", "29 / 30", "31.9%", "62.2%", "0.306", "50.4%", "18.5", "5.8"],
     ["Scratch CNN (tuned)", "59 / 60", "47.4%", "73.0%", "0.465", "96.2%", "48.8", "11.6"],
     ["ResNet-18 frozen", "15 / 15", "60.7%", "87.2%", "0.601", "77.6%", "16.9", "3.9"],
     ["ResNet-18 fine-tuned", "14 / 15", "72.4%", "92.1%", "0.720", "99.1%", "26.7", "4.1"]],
    [2212, 1000, 950, 1000, 850, 1100, 1300, 1000]],
  ["fig", "valcurves", "val_curves_all.png", 0.8, "Validation accuracy per epoch of the four classification runs."],

  ["h2", "Baseline vs. tuned scratch CNN"],
  ["p", "The default scratch run (learning rate 0.001, 30 epochs) reached 31.9%. Its validation accuracy was still rising when the cosine schedule ended. Tuning ({sec:tuning}) moved the learning rate to 0.0003, which gave 39.2% in 30 epochs, and training the tuned model for 60 epochs gave **47.4%**: +15.5 points over the baseline. The longer run converges (validation accuracy is flat from about epoch 46) but overfits heavily: the model fits 96% of the (augmented) training images while validation accuracy stays at 47% ({fig:curves_scratch}). With about 24 training images per species, the network can memorise the training set."],
  ["h2", "Scratch vs. transfer learning"],
  ["p", "Transfer learning dominates. After a single epoch, the fine-tuned ResNet-18 (43.3% validation accuracy) is almost level with the scratch CNN after 60 epochs, and it finishes at 72.4% in 15 epochs and about 4 minutes."],
  ["ul", [
    "**Frozen** features already reach 60.7% with only a linear head trained. ImageNet features locate the bird and its parts well, but they are not specialised for distinguishing similar species, so the frozen model plateaus ({fig:curves_resnet}, left).",
    "**Fine-tuning** lets the encoder adapt to fine-grained details and adds 11.7 points. It also memorises the training set (99% training accuracy); validation loss keeps decreasing, but the 27-point gap between training and validation accuracy shows that it overfits as well.",
  ]],
  ["fig", "curves_scratch", "scratch_tuned_curves.png", 0.85, "Training vs. validation loss and accuracy, tuned scratch CNN."],
  ["fig2", "curves_resnet", [["resnet18_frozen_curves.png", "Frozen."], ["resnet18_finetune_curves.png", "Fine-tuned."]], "Training vs. validation curves of the ResNet-18 models."],
  ["p", "The loss values in the curves include label smoothing, so they cannot reach zero: with smoothing 0.1 over 200 classes the lowest possible loss is about 0.85, which is why the fine-tuned model's training loss stops near 1.1."],

  ["h2", "Milestone 2: classification against overfitting", "expm2"],
  ["table", "runs2", "Overfitting before (M1) and after (M2), measured the same way. “Clean train” is accuracy on the training images *without* augmentation; the gap is clean train minus validation accuracy.",
    ["Run", "Best epoch", "Val acc.", "Clean train", "Gap", "Seconds / epoch"],
    [["Scratch CNN (M1, tuned)", "59 / 60", "47.4%", "99.0%", "51.6", "12"],
     ["Scratch CNN (M2 recipe)", "120 / 120", "46.0%", "78.0%", "31.9", "12"],
     ["ResNet-18 fine-tuned (M1)", "14 / 15", "72.4%", "100.0%", "27.6", "16"],
     ["ResNet-18 (M2 recipe)", "29 / 30", "74.3%", "98.5%", "24.1", "18"],
     ["ConvNeXt-Tiny, 448 px", "25 / 30", "83.2%", "99.8%", "16.6", "96"],
     ["RegNetY-16GF, 384 px", "16 / 20", "**88.0%**", "99.8%", "**11.8**", "206"]],
    [3012, 1300, 1200, 1400, 1100, 1400]],
  ["fig", "curves_m2", "m2_classification_curves.png", 1.0, "Accuracy per epoch of the Milestone 2 classifiers. Training accuracy is measured on the augmented images, half of them blended with MixUp or CutMix, so it lies *below* validation accuracy. The true gap is in {tab:runs2}."],
  ["p", "**Reading the curves ({fig:curves_m2}).** RegNet passes 80% after three epochs: its features already separate most species, and training only adapts them. ConvNeXt needs about ten epochs to flatten, ResNet-18 about fifteen and lower, and the scratch CNN climbs slowly for all 120."],
  ["ul", [
    "**The recipe alone helps ResNet-18 a little.** With the same architecture and resolution the gap falls from 27.6 to 24.1 points and validation accuracy rises from 72.4% to 74.3%. The Milestone 2 run also trains twice as long, so the gain belongs to the recipe and the longer schedule together.",
    "**The scratch CNN memorises far less but is not more accurate.** Its gap falls from 51.6 to 31.9 points, yet validation accuracy is 46.0% against 47.4%. Heavy augmentation makes the task harder for a model with no prior knowledge. Its validation accuracy was still creeping up at epoch 120, by about two points over the last 20 epochs, so a longer run might gain a little more, but it would not approach the pretrained models.",
    "**Better encoders close the gap more than regularization does.** All pretrained models still fit almost every training image (98.5–99.8%). What shrinks the gap from 24 to 12 points is that validation accuracy rises.",
    "**RegNet's validation loss rises while its accuracy improves.** The loss is lowest at epoch 6 (0.587) and reaches 0.762 at epoch 20, while accuracy goes from 85.6% to 87.8%. This looks like over-confidence but is the opposite: on the test set the model is right for 89% of the birds with an average confidence of only 68%. MixUp, CutMix and label smoothing teach it never to be fully sure, which costs loss but not accuracy. This is why we select the checkpoint by accuracy.",
  ]],
  ["h2", "Milestone 2: colorization and captioning", "expm2b"],
  ["table", "runscolor", "Colorization runs. Both encoders use the same decoder, loss, input size and schedule.",
    ["Encoder", "Best epoch", "Train PSNR", "Val PSNR", "Val MAE", "Seconds / epoch"],
    [["ConvNeXt-Tiny", "20 (stopped at 28)", "28.0 dB", "24.98 dB", "10.97", "60"],
     ["RegNetY-16GF", "27 of 30", "28.8 dB", "**25.36 dB**", "**10.44**", "106"]],
    [2112, 1900, 1400, 1400, 1200, 1400]],
  ["p", "**Colorization.** In the first three epochs only the decoder trains, and validation PSNR already passes the gray baseline (22.75 dB), by 1.2 to 1.5 dB. Unfreezing the encoder adds another 0.5 dB in a single epoch. After about epoch 10 the training score keeps climbing while validation hardly moves: the model starts to remember the colours of individual training photos."],
  ["fig", "curves_color", "m2_colorization_curves.png", 0.6, "PSNR per epoch of the colorization models. The dotted line is the gray validation photo without any model."],
  ["table", "runscap", "Captioning runs, with the checkpoint chosen by validation BLEU-4 (greedy decoding).",
    ["Encoder", "Best epoch", "Stopped at", "Val BLEU-4", "Val loss, best epoch", "Lowest val loss", "Seconds / epoch"],
    [["ConvNeXt-Tiny", "4", "9", "0.653", "2.039", "1.899 (epoch 9)", "36"],
     ["RegNetY-16GF", "6", "11", "**0.679**", "1.932", "1.857 (epoch 11)", "54"]],
    [1812, 1000, 1000, 1200, 1500, 1700, 1200]],
  ["p", "**Captioning.** Validation BLEU-4 jumps by up to 0.16 from one epoch to the next, while the validation loss falls steadily. Early stopping on BLEU-4 therefore ended both runs while the loss was still improving. We treat this as a flaw of our first setup and repeated both runs with the checkpoint chosen by validation loss."],
  ["table", "runscap2", "The same captioning runs with the checkpoint chosen by validation loss. Both use all 25 epochs.",
    ["Encoder", "Best epoch", "Val loss", "Val BLEU-4 (greedy)", "Best BLEU-4 of any epoch"],
    [["ConvNeXt-Tiny", "22", "1.823", "0.555", "0.653 (epoch 4)"],
     ["RegNetY-16GF", "24", "**1.814**", "0.566", "0.679 (epoch 6)"]],
    [2212, 1500, 1500, 2100, 2100]],
  ["fig", "curves_caption", "m2_captioning_curves.png", 0.9, "The two ways to choose a captioning checkpoint. Dots mark the lowest validation loss (left) and the highest validation BLEU-4 (right)."],
  ["p", "**The two measures disagree ({fig:curves_caption}).** Validation loss falls until the end, so the model keeps getting better at predicting what people wrote. BLEU-4 peaks within the first six epochs and then drops by about 0.1. Early on, the model knows only a few common sentences, and those score well; later it uses more varied wording, which matches fewer exact four-word phrases. {tab:caploss} compares both versions on the test set."],

  ["h1", "Hyperparameter Tuning", "tuning"],
  ["p", "Tuning was done on the scratch CNN (`src/training/tuning.py`, `python -m src.cli tune`), because it is the model most sensitive to its settings and is cheap to train (about 6 minutes per 30-epoch trial). Every trial uses the base configuration with 30 epochs and the same seed, and is scored by its best validation accuracy."],
  ["p", "**Search space.** We tuned the learning rate and the weight decay of AdamW, the two settings that most directly control how fast and how freely the network fits the small training set."],
  ["ul", [
    "**Grid search:** learning rate ∈ {0.0003, 0.001, 0.003} × weight decay ∈ {0.0005, 0.005, 0.05}, 9 trials.",
    "**Random search [9]:** 9 trials, both parameters drawn log-uniformly from the same ranges (0.0003–0.003 and 0.0005–0.05), seed 0.",
  ]],
  ["p", "Both methods get the same budget and the same bounds, so the comparison is fair."],
  ["table", "grid", "Grid search: best validation accuracy of each trial.",
    ["Learning rate \\ weight decay", "0.0005", "0.005", "0.05"],
    [["0.0003", "38.3%", "**39.2%**", "38.9%"],
     ["0.001", "31.9%", "34.4%", "33.9%"],
     ["0.003", "28.4%", "26.6%", "28.3%"]],
    [3412, 2000, 2000, 2000]],
  ["table", "random", "Random search trials, in the order they were run.",
    ["Trial", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    [["LR (×10^{-3})", "2.10", "0.79", "0.97", "1.82", "0.90", "2.43", "0.57", "1.25", "2.44"],
     ["WD (×10^{-3})", "16.4", "1.6", "3.2", "2.0", "7.3", "5.1", "16.2", "1.6", "46.2"],
     ["Val acc. (%)", "29.5", "33.5", "33.4", "31.9", "33.1", "29.8", "**35.6**", "32.6", "31.9"]],
    [1756, 850, 850, 850, 850, 850, 850, 850, 850, 856]],
  ["table", "tunecompare", "Grid search vs. random search (`outputs/tuning/comparison.csv`).",
    ["Method", "Trials", "Best val acc.", "Best found at", "Minutes to best", "Total minutes", "Mean val acc."],
    [["Grid", "9", "**39.2%**", "2nd trial", "**11.8**", "53.0", "33.3%"],
     ["Random", "9", "35.6%", "7th trial", "40.4", "52.2", "32.4%"]],
    [1312, 900, 1400, 1400, 1500, 1400, 1500]],
  ["fig2", "tuning", [["tuning_best_so_far.png", "Best accuracy found vs. time spent."], ["grid_heatmap.png", "Grid search results."]], "Hyperparameter tuning results."],
  ["p", "**Findings.**"],
  ["ul", [
    "**The learning rate dominates.** Each row of the grid is clearly separated (about 39%, 34% and 28%), and in both searches accuracy rises steadily as the learning rate falls.",
    "**Weight decay barely matters.** Within a row, values differ by 1–3 points, which is close to the noise level of the validation set (about ±1.4 points for 1,199 images).",
    "**Grid search won here**, both in best score (39.2% vs. 35.6%) and in speed (best result after 11.8 instead of 40.4 minutes). Random search is usually better when several hyperparameters matter, because it tries more distinct values of each one [9]. Here only one parameter matters, and its best value lies exactly on the lowest grid point; random search, by chance, drew no learning rate below 0.00057, and its best trial was exactly its lowest learning rate.",
  ]],
  ["p", "**Coarse-to-fine follow-up.** Because the best learning rate lay on the edge of the range, we ran a second grid below it with weight decay fixed at 0.005: learning rate 0.0001 gave 30.4%, 0.00015 gave 36.4% and 0.0002 gave 37.9%. Accuracy therefore peaks at 0.0003 and falls on both sides, confirming it as the optimum rather than an artefact of the range. The lowest learning rates were not unstable but too slow: they had not converged within 30 epochs."],
  ["p", "**Final choice.** Learning rate 0.0003 and weight decay 0.005, trained for 60 instead of 30 epochs because the best tuning trials were still improving at epoch 30. The pretrained models were not searched: they use standard fine-tuning settings, because one RegNet run takes over an hour and tuning was optional in Milestone 2."],

  ["h1", "Experiment Tracking", "tracking"],
  ["p", "Every run is logged to MLflow [13] (SQLite backend, `mlflow.db`): all hyperparameters, the device, the total and trainable parameter counts, per-epoch training and validation loss, accuracy, macro precision, recall, F1 and top-5 accuracy, the learning rate, the training-curve plot, and the best checkpoint. Classification runs are in the experiment `classification` and the 21 tuning trials in `tuning_scratch`, each tagged with its search method. The Milestone 2 runs were tracked the same way on Kaggle, with two more experiments: `colorization` (PSNR and MAE) and `captioning` (BLEU-1 to BLEU-4 and ROUGE-L). Any run can be opened with `mlflow ui --backend-store-uri sqlite:///mlflow.db`. {tab:runs}–{tab:random} and {fig:valcurves} are exported from these runs."],
  ["fig", "mlflow", "mlflow_ui.png", 0.75, "MLflow UI comparing the four Milestone 1 classification runs: run details, logged parameters and final metrics."],

  ["h1", "Evaluation", "evaluation"],
  ["h2", "Classification metrics"],
  ["p", "With TP_{c}, FP_{c} and FN_{c} the true positives, false positives and false negatives of class c, and C = 200 classes:"],
  ["ul", [
    "**Accuracy** — the fraction of images whose top prediction is the correct species. It answers “how often is the model right?”.",
    "**Macro precision** = (1/C) Σ_{c} TP_{c} / (TP_{c} + FP_{c}) — when the model predicts a species, how often it is correct, averaged so every species counts equally.",
    "**Macro recall** = (1/C) Σ_{c} TP_{c} / (TP_{c} + FN_{c}) — of the images of a species, how many the model finds.",
    "**Macro F1** — the average over classes of the harmonic mean of precision and recall. It is low if a model ignores some classes, even when overall accuracy looks good.",
    "**Top-5 accuracy** — the fraction of images whose correct species is among the five highest-scoring predictions. For fine-grained data it shows whether errors are “near misses” between similar species.",
    "**Confusion matrix** — counts of true vs. predicted class; it shows which species are confused with each other.",
  ]],
  ["h2", "Classification results", "testcls"],
  ["table", "test", "All final classifiers on the test set (5,793 images). TTA averages the prediction for the image and its mirror image.",
    ["Model", "Test acc.", "With TTA", "Precision", "Recall", "F1", "Top-5"],
    [["Scratch CNN (M1, tuned)", "49.6%", "—", "0.504", "0.499", "0.495", "76.6%"],
     ["Scratch CNN (M2 recipe)", "49.1%", "49.6%", "0.490", "0.494", "0.479", "77.2%"],
     ["ResNet-18 frozen (M1)", "64.3%", "—", "0.649", "0.647", "0.643", "89.1%"],
     ["ResNet-18 fine-tuned (M1)", "74.4%", "—", "0.751", "0.746", "0.743", "92.3%"],
     ["ResNet-18 (M2 recipe)", "75.5%", "77.1%", "0.762", "0.757", "0.755", "94.1%"],
     ["ConvNeXt-Tiny, 448 px", "84.8%", "84.9%", "0.851", "0.848", "0.847", "97.0%"],
     ["**RegNetY-16GF, 384 px**", "**89.3%**", "**89.5%**", "**0.897**", "**0.894**", "**0.892**", "**98.2%**"]],
    [2812, 1100, 1100, 1100, 1100, 1100, 1100]],
  ["p", "The best model names the right species for nine of ten birds among 200 species, and the right species is in its top five for 98% of them. For every model precision, recall and F1 stay within about one point of accuracy, so no score comes from mastering a few easy species. With 5,793 test images the 95% margin is about ±0.8 points for RegNet and ±1.3 for the scratch CNN, so every step between the four architectures is far larger than chance, while the two scratch runs are equal within noise."],

  ["h2", "Why each classifier scores what it scores", "whycls"],
  ["p", "**Why the scratch CNN stops near 50%.** It has to learn everything, including what an edge or a feather is, from 4,795 photos. Its training and validation curves show that it can fit the data but not generalise from it: 78% on clean training images against 46% on validation. Stronger regularization lowered what it memorises (from 99% to 78% of the training images) without raising what it understands, which is the sign of a model limited by *data*, not by regularization. Its 128-pixel input also removes many of the marks that separate similar species."],
  ["p", "**Why frozen ResNet-18 beats it by 15 points with 0.1 M trained weights.** ImageNet has already taught it edges, textures and animal parts. It stops at 64% because those features were made to separate *dog from bird*, not one sparrow from another."],
  ["p", "**Why fine-tuning adds 10 points more.** The encoder may now change its features to the details that matter for birds. It stops near 75% because 224 pixels and 512 channels leave little room for such details; the Milestone 2 recipe adds only 1.1 points (2.7 with TTA), so overfitting was not its main limit."],
  ["p", "**Why ConvNeXt is 9 points above ResNet-18.** Three things changed together: twice the resolution per side (four times the pixels), a stronger architecture, and 2.5 times the parameters. We do not have one run per change, so the linear-probe and resolution experiments below are used to estimate their shares."],
  ["p", "**Why RegNet is another 4.5 points higher at a lower resolution.** It wins with 384 instead of 448 pixels, so input detail cannot be the reason. What sets it apart is the pretraining on 3.6 billion images and its size. Its first epochs agree: it reaches 76.7% validation accuracy after two epochs, when ConvNeXt is at 3.8%. (Part of that head start is ConvNeXt's longer warm-up, two epochs instead of one, and its slower weight average.)"],
  ["table", "probe", "What each encoder knows *before* it sees our task: a linear classifier on the untouched pretrained features, all at 224 pixels.",
    ["Encoder", "Pretraining", "Features", "Val acc. of the linear probe"],
    [["ResNet-18", "ImageNet", "512", "60.6%"], ["ConvNeXt-Tiny", "ImageNet", "768", "72.2%"], ["RegNetY-16GF", "Instagram (SWAG) + ImageNet", "3024", "**83.1%**"]],
    [2300, 3000, 1400, 2712]],
  ["table", "resolution", "Validation accuracy of the trained classifiers when tested at other input sizes. Bold: the size used in training.",
    ["Model", "128", "224", "320", "384", "448"],
    [["Scratch CNN (M2)", "**46.0%**", "36.0%", "20.0%", "14.4%", "10.0%"], ["ResNet-18 (M2)", "59.1%", "**74.3%**", "72.1%", "65.4%", "57.6%"], ["ConvNeXt-Tiny", "61.0%", "79.0%", "83.1%", "82.8%", "**83.2%**"], ["RegNetY-16GF", "69.1%", "84.7%", "87.6%", "**88.0%**", "87.5%"]],
    [2912, 1300, 1300, 1300, 1300, 1300]],
  ["p", "**Pretraining matters most.** The encoders differ by more than 20 points before any fine-tuning, at the same input size ({tab:probe}). RegNet's untouched features with a linear classifier (83.1%) already equal the fully fine-tuned ConvNeXt (83.2%). The probe cannot tell the pretraining data from the larger network, because RegNet has both."],
  ["p", "**Resolution matters, but saturates.** Shown only 224 pixels, ConvNeXt drops from 83.2% to 79.0% ({tab:resolution}). So roughly half of its 9-point lead over ResNet-18 comes from resolution, and the rest from better features. This is an estimate, since the model was not trained at 224. Above 320 pixels neither ConvNeXt nor RegNet gains much, and RegNet at 224 pixels still beats ConvNeXt at 448."],
  ["p", "**Why RegNet does not go higher.**"],
  ["ul", [
    "**It has run out of training signal.** It classifies 99.8% of the training images correctly, so they give it almost nothing more to learn; only new images or stronger constraints could.",
    "**Very little data.** There are 24 training images per species, because 20% of the official training set is used for validation. Published results normally train on all 30.",
    "**Species that look alike.** The right species is in the top five for 98.2% of the test images, so most errors choose among a few close candidates rather than miss the bird.",
  ]],
  ["table", "errors", "Types of error on the test set (with TTA). A group is the last word of the species name, for example Gull or Sparrow.",
    ["Model", "Errors", "Within the same group", "Right group", "Mean confidence"],
    [["Scratch CNN (M2)", "2,920", "31%", "65.3%", "33%"], ["ResNet-18 (M2)", "1,328", "47%", "88.0%", "58%"], ["ConvNeXt-Tiny", "873", "55%", "93.2%", "63%"], ["RegNetY-16GF", "610", "**67%**", "**96.5%**", "68%"]],
    [2612, 1300, 2200, 1600, 1700]],
  ["p", "**The better the model, the finer its mistakes** ({tab:errors}). Two thirds of RegNet's errors stay inside the right group. Its most confused pairs are American Crow and Common Raven (15 of 60 test images), Common and Forster's Tern (14), and American and Fish Crow (13): birds that people often separate by size, voice or location, which a photo may not show. Gulls (72%) and terns (73%) are the weakest groups; woodpeckers (98%) and auklets (98%) are the strongest."],
  ["fig", "pairs", "confused_pairs.jpg", 0.85, "Example photos of the four species pairs RegNet confuses most (top against bottom)."],
  ["p", "**Combining models did not help.** We averaged the predictions of every subset of the four models and chose the best on validation: ConvNeXt + RegNet (87.7% against 87.6% for RegNet alone, both with TTA). On the test set it reaches 89.4%, against 89.5% for RegNet alone. Averaging helps when models are similarly good and fail differently. Here ConvNeXt is 4.5 points weaker, so what it corrects and what it spoils cancel out. We therefore keep the single model, which is also cheaper."],
  ["p", "**Against the 90% target.** RegNet reaches 89.3%, or 89.5% with TTA. That is 0.5 points below the target and inside the margin of error, but we do not claim 90%."],

  ["fig2", "confusion", [["scratch_tuned_confusion.png", "Scratch CNN (tuned)."], ["resnet18_finetune_confusion.png", "ResNet-18 fine-tuned."]], "Normalized test confusion matrices of two Milestone 1 models (200×200; rows are true classes). The fine-tuned model has a much sharper diagonal. Its errors form small blocks next to the diagonal: the class list is ordered by family, so these are confusions within a family, most visibly gulls (classes 58–65), sparrows (112–132), terns (140–146) and warblers (157–181)."],

  ["h2", "Colorization and captioning metrics"],
  ["ul", [
    "**PSNR** (dB) = 10·log10(1 / mean squared pixel error). Higher is better; +3 dB means half the squared error. It is always compared with the PSNR of the *gray* photo, because gray is already close to a dull bird.",
    "**MAE** — the average absolute pixel error on the 0–255 scale. Unlike PSNR it does not punish a few large errors extra.",
    "**BLEU-1 to BLEU-4** [26] — how many of the generated words (BLEU-1) or up to four-word phrases (BLEU-4) appear in the human captions, with a penalty for captions that are too short.",
    "**ROUGE-L** [27] — the longest word sequence shared, in order, with a human caption. It rewards covering the sentence, not only matching phrases.",
  ]],
  ["p", "Both families have a blind spot. PSNR rewards a safe brownish gray over a vivid but slightly wrong colour, and BLEU rewards common phrases even if they describe another bird. We therefore also measure output saturation, colour-word correctness and simple baselines."],
  ["h2", "Colorization results", "testcolor"],
  ["table", "colortest", "Colorization on the test set (5,793 images).",
    ["Model", "PSNR", "Gain over gray", "MAE", "Photos better than gray", "Colour strength"],
    [["Gray photo (baseline)", "22.68 dB", "—", "—", "—", "0"],
     ["U-Net, ConvNeXt encoder", "24.76 dB", "+2.07 dB", "11.12", "77.5%", "13.7"],
     ["**U-Net, RegNet encoder**", "**25.21 dB**", "**+2.52 dB**", "**10.62**", "**79.8%**", "13.8"],
     ["Real photos", "—", "—", "0", "—", "17.9"]],
    [2612, 1200, 1500, 900, 1800, 1400]],
  ["p", "Colour strength is the mean chroma, the distance of a pixel from gray in the a/b plane. A gain of 2.52 dB means 44% less squared error than leaving the photo gray."],
  ["table", "colorthirds", "PSNR gain over the gray photo, for test photos split into three equal groups by how colourful the real photo is.",
    ["Photos", "Gray PSNR", "Gain, ConvNeXt", "Gain, RegNet", "Real chroma", "RegNet chroma"],
    [["Dull third", "28.85 dB", "−0.72 dB", "−0.41 dB", "7.2", "8.1"],
     ["Middle third", "21.94 dB", "+2.56 dB", "+3.12 dB", "16.1", "13.2"],
     ["Colourful third", "17.25 dB", "+4.39 dB", "**+4.86 dB**", "30.4", "20.0"]],
    [1912, 1500, 1500, 1500, 1500, 1500]],
  ["fig", "colorsamples", "colorization_models.jpg", 0.62, "Colorization of six random test photos: gray input, ConvNeXt encoder, RegNet encoder, real photo."],
  ["p", "**What the photos show ({fig:colorsamples}).** Colours with a strong cue come out right: yellow bellies, blue sky, gray water. RegNet recognises the gray head of the second bird, which ConvNeXt paints brown, but both miss its yellow belly. For the rust-coloured grebe in row 4 both models stay almost gray, and for the green background in row 5 they guess a pale sky, because nothing in the gray photo reveals the colour."],
  ["p", "**Why RegNet is better than ConvNeXt.** Decoder design, loss and schedule are the same, so the encoder makes the difference. RegNet is better in all three groups of photos. Two explanations fit. First, it recognises species better ({tab:test}), and the species largely decides the colours. Second, its U-Net has one more skip connection, at 112×112 pixels, and a larger decoder (8.5 M against 3.7 M parameters). We cannot separate the two without another run. The difference is small (0.45 dB) compared with the 2 dB that either model gains over gray."],
  ["p", "**Why PSNR does not go higher.** Gray does not determine colour. A gray bird may be red or green, and the background could be almost anything. Faced with several plausible colours, the loss rewards a cautious compromise: our colours reach only 77% of the real colour strength, and 66% for the most colourful photos. On dull photos the gray image is already close to perfect, and the colour the model adds does harm (−0.41 dB). Finally, PSNR counts every pixel, so background the model can only guess weighs as much as the bird."],
  ["p", "**What would help.** A loss that gives rare, strong colours more weight, or a generative model that commits to one plausible colour, would give more vivid photos, but probably a lower PSNR."],
  ["h2", "Captioning results", "testcaption"],
  ["table", "captest", "Captioning on the test set (beam search, width 3), with checkpoints chosen by validation BLEU-4, next to three reference points.",
    ["Captions", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L", "Colour words right", "Different captions"],
    [["ConvNeXt encoder", "0.921", "0.840", "0.758", "0.678", "0.755", "97.8%", "1.2%"],
     ["RegNet encoder", "0.918", "0.841", "0.763", "0.686", "0.758", "96.8%", "1.9%"],
     ["RegNet captions, wrong photos", "0.863", "0.746", "0.642", "0.543", "0.690", "71.2%", "—"],
     ["One fixed caption for all photos", "0.874", "0.771", "0.673", "0.575", "0.706", "74.9%", "—"],
     ["A human (against the others)", "0.738", "0.530", "0.358", "0.233", "0.481", "92.0%", "99.2%"]],
    [2612, 850, 850, 850, 850, 950, 1250, 1200]],
  ["p", "*Colour words right* is the share of colour words in a caption that at least one human also used for that photo. *Different captions* is the number of distinct sentences divided by the number of photos. The fixed caption is the most common one in the training set: “this bird has wings that are brown and has a white belly”."],
  ["p", "**Why BLEU is so high.** Not because the captions are better than a human's, although they score three times higher in BLEU-4. Each photo has ten human captions written in the same style, so a safe sentence almost always matches one of them. A *single fixed sentence* for all photos already reaches 0.575. Humans score low because they choose different details and words (99% of their captions are unique). BLEU must therefore be read as the distance from 0.575, not from zero."],
  ["p", "**Do the models look at the image?** Yes. If the same captions are given to the wrong photos, BLEU-4 falls from 0.686 to 0.543 and correct colour words fall from 97% to 71%. The colours they name are nearly always right."],
  ["p", "**What they do not do.** They describe little beyond colour. RegNet uses about 110 different sentences and 40 different words for 5,793 photos. Cross-entropy training rewards the most likely next word, beam search looks for the most likely sentence, and choosing the checkpoint by BLEU-4 prefers stock phrases. All three push towards safe captions. Wider beams do not help: width 5 gives 0.685."],
  ["p", "**Why the two encoders are so close.** RegNet is 4.5 points better at naming species, but only 0.007 better in BLEU-4. The captions need coarse facts (belly colour, wing colour, bill length) that both encoders already see, so the decoder and the metric are the limit, not the encoder."],
  ["table", "caploss", "Checkpoint chosen by BLEU-4 or by loss, on the test set. “Greedy” takes the most likely word each time; “beam” is beam search with width 3.",
    ["Encoder, checkpoint chosen by", "BLEU-4 beam", "BLEU-4 greedy", "Wrong photos", "Colour words right", "Different captions, beam", "Different captions, greedy"],
    [["ConvNeXt, BLEU-4", "0.678", "0.653", "0.544", "97.8%", "70", "272"],
     ["ConvNeXt, loss", "0.681", "0.565", "0.528", "97.8%", "140", "899"],
     ["RegNet, BLEU-4", "**0.686**", "**0.684**", "0.543", "96.8%", "110", "145"],
     ["RegNet, loss", "0.679", "0.570", "0.520", "97.8%", "160", "1,041"]],
    [2412, 1100, 1100, 1100, 1200, 1250, 1250]],
  ["p", "**Did training longer help?** Not in score: with beam search all four models lie between 0.678 and 0.686. It did help in substance. The loss-selected RegNet writes 160 instead of 110 different sentences, and depends more on the photo: its BLEU-4 falls by 0.159 on wrong photos, against 0.143 before."],
  ["p", "**Why the decoding method matters more than the checkpoint.** With greedy decoding the loss-selected RegNet writes 1,041 different captions, yet its BLEU-4 is only 0.570, below the single fixed sentence (0.575). At the same time 97.6% of its colour words are right, so the captions are not worse descriptions; they are just worded less like the references. Beam search takes the same model back to stock phrases and to 0.679. This is the clearest evidence that BLEU rewards safe wording on this dataset."],
  ["fig", "capsamples", "caption_samples.jpg", 0.9, "Six random test photos with the caption of the final model (RegNet, beam search) and one of the human captions."],
  ["p", "**What the captions look like ({fig:capsamples}).** Every sentence has the same form, “this bird has wings that are … and has a …”. The colours fit the photos, but what makes each bird special is missing: the yellow patch on the side of the bird in row 2, or the black cap of the third bird."],

  ["h1", "Explainability: Grad-CAM", "gradcam"],
  ["p", "Grad-CAM [10] (`src/visualization/gradcam.py`, `python -m src.cli explain`) shows which image regions pushed the model towards a class. For the class score y^{c} and the feature maps A^{k} of the last convolutional stage, each channel gets the weight α^{c}_{k} = (1/Z) Σ_{i,j} ∂y^{c} / ∂A^{k}_{ij} (the average gradient), and the heatmap is L^{c} = ReLU(Σ_{k} α^{c}_{k} A^{k}), upsampled to the image size. The last stage is used because it has the most class-specific features that still keep a spatial layout. The heatmaps are coarse because that layer is small (4×4 for the scratch CNN, 7×7 for ResNet-18)."],
  ["fig", "gradcam_compare", "gradcam_comparison.jpg", 0.7, "The same validation images explained by three Milestone 1 models. Green labels are correct predictions, red labels wrong ones."],
  ["p", "**Comparison of the Milestone 1 models ({fig:gradcam_compare}).**"],
  ["ul", [
    "The **fine-tuned ResNet-18** attends to the bird in every row, usually its head and breast, with high confidence (76–96%).",
    "The **frozen ResNet-18** focuses on small, specific regions (the Seaside Sparrow's throat, the Vireo's chest). Its error is telling: it calls a Blue Grosbeak an Indigo Bunting, a very similar blue bird, because generic ImageNet features find the right region but cannot separate close species. For the Horned Grebe its heatmap is empty: no region supports the predicted class strongly, a known limitation of Grad-CAM.",
    "The **scratch CNN** gets five of the six images right and often looks at the bird (the Kingfisher's crest, the Sparrow's head), but its heatmaps are broad and spill into the background. For the Horned Grebe it looks at the *pebbles* under the bird and is wrong. The untuned baseline relied on background even more: it predicted waterbirds from the water around them.",
  ]],
  ["fig", "gradcam_scratch", "gradcam_scratch_tuned.jpg", 0.95, "Scratch CNN (tuned): six correct and six wrong validation predictions."],
  ["p", "**Scratch CNN, correct vs. wrong ({fig:gradcam_scratch}).** Correct predictions mostly centre on the bird (the Scott Oriole at 95%, the Laysan Albatross at 85%). Wrong predictions fall into two groups. *Background shortcuts:* the Heermann Gull is called a Brown Pelican while the heatmap sits on the water, the Great Crested Flycatcher becomes a Myrtle Warbler with the heatmap on the branch, and the Crested Auklet is judged from the rock beside it. *Similar species:* Henslow Sparrow vs. Clay-colored Sparrow, and a Shiny Cowbird called a White-necked Raven (both all-black). The wrong predictions also have low confidence (17–53%)."],
  ["fig", "gradcam_resnet", "gradcam_resnet18_finetune.jpg", 0.95, "ResNet-18 fine-tuned: six correct and six wrong validation predictions."],
  ["p", "**Fine-tuned ResNet-18, correct vs. wrong ({fig:gradcam_resnet}).** Correct predictions focus tightly on the head and breast, where the species-defining marks are (the White-crowned Sparrow's head stripes, the Meadowlark's black V). Most errors are between *near-identical species* while the model still looks at the bird: Herring Gull vs. California Gull, Hooded Warbler vs. Wilson's Warbler (with 89% confidence), Red-faced vs. Brandt's Cormorant. The remaining errors come from *hard images*: a small flying Yellow-breasted Chat with almost no heatmap, and a Mangrove Cuckoo mostly hidden by leaves, where the model looks at the branches. One correct prediction (Ovenbird, 11%) is right with very low confidence while looking at the edge of the bird rather than its distinctive head and breast, so not every correct answer is correct for a convincing reason."],

  ["fig", "gradcam_convnext", "gradcam_convnext.jpg", 0.8, "ConvNeXt-Tiny (Milestone 2): six correct and six wrong test predictions."],
  ["fig", "gradcam_regnet", "gradcam_regnet.jpg", 0.8, "RegNetY-16GF (Milestone 2): six correct and six wrong test predictions."],
  ["p", "**ConvNeXt against RegNet ({fig:gradcam_convnext}, {fig:gradcam_regnet}).** Both look at the bird in almost every photo, and hardly at the background. They differ in how precisely. ConvNeXt covers a large part of the bird (the crow's whole body, the wren's breast), sometimes several parts (the tern's bill *and* red legs). RegNet usually lights up one small spot, most often the head: the face of the House Sparrow, the crown stripes of the Clay-colored Sparrow, the ringed eye of the Canada Warbler. Those are the marks a field guide uses, which fits its better score on look-alike species. The maps are also finer than those of ResNet-18, because the larger input gives a 12×12 grid for RegNet and 14×14 for ConvNeXt."],
  ["p", "**Their mistakes are a different kind of mistake.** The wrong predictions of both models are mostly sister species, made while looking at the right place: Eared against Horned Grebe (both models), Loggerhead against Great Grey Shrike, Ruby-throated against Rufous Hummingbird. RegNet also fails when the head is missing (the Ani seen from behind, at 13% confidence)."],
  ["p", "**Some “errors” are wrong labels.** The photo labelled *Orchard Oriole* in {fig:gradcam_regnet} clearly shows a bird of prey, and the one labelled *Blue Jay* looks like a scrub jay; both models answer *Florida Jay*, the dataset's scrub jay. An earlier study estimated that at least 4% of the CUB labels are wrong [31]. Part of the missing 10% therefore cannot be won by a better model, and no score on this test set should be read as exact to the last point."],

  ["h1", "Benchmarking", "bench"],
  ["p", "**Published results.** Our test numbers use the official CUB test split (minus the one leaked image) and top-1 accuracy, the standard metric for this dataset, so they are comparable in split and metric. Reported results on CUB-200-2011:"],
  ["table", "literature", "Published top-1 accuracy on the CUB-200-2011 test set.",
    ["Method", "Backbone / input", "Top-1"],
    [["ResNet-50 fine-tuned baseline [15]", "ResNet-50, 448 px", "84.5–84.9%"],
     ["Bilinear CNN [11]", "VGG-D + VGG-M, 448 px", "84.1%"],
     ["TransFG [12]", "ViT-B/16 (ImageNet-21k), 448 px", "91.7%"],
     ["Ours: ResNet-18 (M2 recipe)", "ResNet-18, 224 px", "75.5%"],
     ["Ours: ConvNeXt-Tiny", "ConvNeXt-Tiny, 448 px", "84.8%"],
     ["**Ours: RegNetY-16GF**", "RegNetY-16GF (SWAG), 384 px", "**89.3%**"]],
    [3812, 3600, 2000]],
  ["p", "Our ConvNeXt-Tiny matches the fine-tuned ResNet-50 baseline and the bilinear CNN, with the same resolution and no special fine-grained module. RegNet is about 5 points above them and 2.4 points below TransFG. The comparison has three caveats: the published models train on all 5,994 training images while we hold out 20% for validation; our RegNet was pretrained on far more images than the ResNet-50 and bilinear models; and TransFG selects the discriminative image parts, which our models do not."],
  ["p", "**Another team (Milestone 1).** We also compared against another team's validation results on the same dataset (their own random 80/20 split, about 1,200 validation images):"],
  ["table", "otherteam", "Validation accuracy compared with another team (different splits; indicative only).",
    ["Setting", "Other team", "Ours"],
    [["Scratch CNN", "9.4% (0.44 M params, 20 epochs)", "**47.4%** (4.82 M params, tuned, 60 epochs)"],
     ["Frozen encoder", "58.3% (ResNet-50)", "**60.7%** (ResNet-18)"],
     ["Partially fine-tuned", "72.3% (ResNet-50)", "—"],
     ["Fully fine-tuned", "**74.3%** (ResNet-50)", "72.4% (ResNet-18)"],
     ["Top-5, fully fine-tuned", "92.5%", "92.1%"]],
    [2612, 3200, 3600]],
  ["p", "The comparison is not fully fair — different validation images, unknown input sizes and no test results on their side — so differences of one or two points are within noise. Two conclusions still hold. First, their scratch CNN underfits (10.9% training accuracy), while ours reaches 96%; model capacity, batch normalization and the learning-rate tuning make the difference. Second, ResNet-50 is only about 2 points better than our ResNet-18 at twice the size, suggesting that at 224 pixels resolution and pretraining matter more than depth."],

  ["h1", "Final Model Selection", "selection"],
  ["p", "**Classification: RegNetY-16GF.** It is best on every metric (89.3% test accuracy, 89.5% with TTA, 0.892 macro F1, 98.2% top-5) and has the smallest generalization gap. Its price is size and speed. When a small or fast model is needed, ConvNeXt-Tiny gives up 4.5 points for about a third of the parameters and compute, and takes 11 instead of 21 ms per image on a T4."],
  ["p", "**Colorization: the U-Net with the RegNet encoder.** It is better on validation (25.36 against 24.98 dB), and the test set confirms it on every measure. It takes 1.8 times as long to train."],
  ["p", "**Captioning: the Transformer with the RegNet encoder, checkpoint chosen by BLEU-4.** It has the highest validation BLEU-4 (0.679), the measure we had chosen before the comparison, and the test set agrees (0.686). The difference to the other three versions is small. If varied captions mattered more than BLEU, the loss-selected RegNet would be the better choice, so we keep both checkpoints."],

  ["h1", "Failures and Limitations", "limits"],
  ["ul", [
    "**The 90% target was missed by half a point.** RegNet reaches 89.5% with TTA. Combining it with ConvNeXt did not help, and {tab:resolution} suggests that a larger input would not either. The most promising next step is to train on all 30 images per species once the settings are fixed.",
    "**Overfitting is reduced, not solved.** The gap of the best model is 12 points, and it still fits 99.8% of the training images.",
    "**Heavy regularization did not help the scratch CNN** (49.1% vs. 49.6% on the test set): its limit is the amount of data.",
    "**The steps between encoders change several things at once** (resolution, architecture, size and pretraining), because a full grid of runs was too expensive.",
    "**Possible overlap with pretraining data.** The authors of CUB warn that some of its images also appear in ImageNet, and Instagram images cannot be checked. This affects all pretrained models, ours and published ones.",
    "**Background shortcuts.** Grad-CAM shows the scratch model still uses water, rocks and branches as cues. Object-centred cropping (the original CUB bounding boxes) could reduce this.",
    "**The default learning rate was too high.** Our first scratch run used 0.001 and reached 31.9%; tuning found 0.0003 (+7 points). The best value was also at the edge of the first search range, which we only discovered and fixed with the coarse-to-fine search.",
    "**Random search underperformed** for this two-parameter problem because its draws missed the low learning-rate region.",
    "**Small validation set.** ±1.4 points of noise makes small differences (e.g. between weight-decay values) inconclusive.",
    "**Low resolution.** 128 pixels for the scratch model and 224 for ResNet-18 lose fine details, which is why Milestone 2 moved to 384 and 448.",
    "**The captions are formulaic.** They name the main colours correctly but use a handful of sentence patterns. Training with a reward for distinctive captions, or a measure other than BLEU, would be the next step.",
    "**Colours are cautious.** The colorized photos reach 77% of the real colour strength, and dull photos get slightly worse than plain gray.",
    "**Label errors in the dataset.** Grad-CAM revealed test photos whose label looks wrong ({sec:gradcam}). We did not correct them, so that our numbers stay comparable with published ones.",
    "**Single seed.** Every result comes from one run (seed 42); we did not measure run-to-run variance.",
  ]],

  ["h1", "Team Contributions", "team"],
  ["p", "All three members worked together on the same laptop on every part."],

  ["refs", [
    "C. Wah, S. Branson, P. Welinder, P. Perona and S. Belongie. The Caltech-UCSD Birds-200-2011 Dataset. Technical Report CNS-TR-2011-001, California Institute of Technology, 2011.",
    "S. Reed, Z. Akata, H. Lee and B. Schiele. Learning Deep Representations of Fine-Grained Visual Descriptions. In *CVPR*, 2016.",
    "K. He, X. Zhang, S. Ren and J. Sun. Deep Residual Learning for Image Recognition. In *CVPR*, 2016.",
    "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li and L. Fei-Fei. ImageNet: A Large-Scale Hierarchical Image Database. In *CVPR*, 2009.",
    "S. Ioffe and C. Szegedy. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. In *ICML*, 2015.",
    "I. Loshchilov and F. Hutter. Decoupled Weight Decay Regularization. In *ICLR*, 2019.",
    "I. Loshchilov and F. Hutter. SGDR: Stochastic Gradient Descent with Warm Restarts. In *ICLR*, 2017.",
    "C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens and Z. Wojna. Rethinking the Inception Architecture for Computer Vision. In *CVPR*, 2016.",
    "J. Bergstra and Y. Bengio. Random Search for Hyper-Parameter Optimization. *Journal of Machine Learning Research*, 13:281–305, 2012.",
    "R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh and D. Batra. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. In *ICCV*, 2017.",
    "T.-Y. Lin, A. RoyChowdhury and S. Maji. Bilinear CNN Models for Fine-grained Visual Recognition. In *ICCV*, 2015.",
    "J. He, J.-N. Chen, S. Liu, A. Kortylewski, C. Yang, Y. Bai and C. Wang. TransFG: A Transformer Architecture for Fine-Grained Recognition. In *AAAI*, 2022.",
    "MLflow: An open source platform for the machine learning lifecycle. https://mlflow.org",
    "A. Paszke et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In *NeurIPS*, 2019.",
    "Y. Gao, X. Han, X. Wang, W. Huang and M. Scott. Channel Interaction Networks for Fine-Grained Image Categorization. In *AAAI*, 2020.",
    "Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell and S. Xie. A ConvNet for the 2020s. In *CVPR*, 2022.",
    "I. Radosavovic, R. P. Kosaraju, R. Girshick, K. He and P. Dollár. Designing Network Design Spaces. In *CVPR*, 2020.",
    "M. Singh et al. Revisiting Weakly Supervised Pre-Training of Visual Perception Models. In *CVPR*, 2022.",
    "O. Ronneberger, P. Fischer and T. Brox. U-Net: Convolutional Networks for Biomedical Image Segmentation. In *MICCAI*, 2015.",
    "A. Vaswani et al. Attention Is All You Need. In *NeurIPS*, 2017.",
    "K. Xu et al. Show, Attend and Tell: Neural Image Caption Generation with Visual Attention. In *ICML*, 2015.",
    "H. Zhang, M. Cisse, Y. N. Dauphin and D. Lopez-Paz. mixup: Beyond Empirical Risk Minimization. In *ICLR*, 2018.",
    "S. Yun et al. CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features. In *ICCV*, 2019.",
    "S. G. Müller and F. Hutter. TrivialAugment: Tuning-free Yet State-of-the-Art Data Augmentation. In *ICCV*, 2021.",
    "Z. Zhong, L. Zheng, G. Kang, S. Li and Y. Yang. Random Erasing Data Augmentation. In *AAAI*, 2020.",
    "K. Papineni, S. Roukos, T. Ward and W.-J. Zhu. BLEU: a Method for Automatic Evaluation of Machine Translation. In *ACL*, 2002.",
    "C.-Y. Lin. ROUGE: A Package for Automatic Evaluation of Summaries. In *ACL Workshop*, 2004.",
    "O. Press and L. Wolf. Using the Output Embedding to Improve Language Models. In *EACL*, 2017.",
    "J. Hu, L. Shen and G. Sun. Squeeze-and-Excitation Networks. In *CVPR*, 2018.",
    "A. Odena, V. Dumoulin and C. Olah. Deconvolution and Checkerboard Artifacts. *Distill*, 2016.",
    "G. Van Horn, S. Branson, R. Farrell, S. Haber, J. Barry, P. Ipeirotis, P. Perona and S. Belongie. Building a Bird Recognition App and Large Scale Dataset with Citizen Scientists: The Fine Print in Fine-Grained Dataset Collection. In *CVPR*, 2015.",
  ]],
];

const ABSTRACT = "We build an end-to-end system on CUB-200-2011 in which one visual encoder serves three tasks: classifying 200 bird species, colorizing gray photos and writing captions. We compare a CNN trained from scratch with ImageNet-pretrained ResNet-18 and ConvNeXt-Tiny encoders and a RegNetY-16GF pretrained on billions of images. On the official test split they reach 49.6%, 75.5%, 84.8% and 89.3% top-1 accuracy (89.5% with test-time augmentation). Stronger regularization narrows overfitting only slightly; stronger pretrained encoders narrow it far more. The encoder then becomes the downsampling half of a U-Net that predicts colour in Lab space (25.2 dB PSNR, against 22.7 dB for the gray photo), and the frozen eye of a Transformer decoder that writes captions (BLEU-4 0.686, against 0.575 for one fixed sentence). For every model we explain why it is built the way it is and what limits its score.";

const AUTHORS = [
  ["Mohamed Wael Ahmed ElHadary", "23P0043"],
  ["Kerolos Bassem", "23P0136"],
  ["Andrea Aziz Fathy", "23P0379"],
];

// ---------------------------------------------------------------------------
// Numbering of sections, figures and tables (resolved before rendering)
// ---------------------------------------------------------------------------
const refs = {};
{
  let s = 0, f = 0, t = 0;
  for (const b of CONTENT) {
    if (b[0] === "h1") { s++; if (b[2]) refs["sec:" + b[2]] = `Section ${s}`; }
    if (b[0] === "fig" || b[0] === "fig2") refs["fig:" + b[1]] = `Figure ${++f}`;
    if (b[0] === "table") refs["tab:" + b[1]] = `Table ${++t}`;
  }
}
const resolve = (s) => s.replace(/\{(fig|tab|sec):([a-z0-9_]+)\}/g, (m, k, n) => {
  const r = refs[`${k}:${n}`];
  if (!r) throw new Error("undefined reference " + m);
  return r;
});

// Inline markup -> TextRuns
function runs(text, base = {}) {
  const out = [];
  const re = /\*\*(.+?)\*\*|\*(.+?)\*|`(.+?)`|_\{(.+?)\}|\^\{(.+?)\}/g;
  let last = 0, m;
  text = resolve(text);
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    if (m[1] !== undefined) out.push(...runs(m[1], { ...base, bold: true }));
    else if (m[2] !== undefined) out.push(...runs(m[2], { ...base, italics: true }));
    else if (m[3] !== undefined) out.push(new TextRun({ text: m[3], ...base, font: "Consolas", size: 19 }));
    else if (m[4] !== undefined) out.push(new TextRun({ text: m[4], ...base, subScript: true }));
    else out.push(new TextRun({ text: m[5], ...base, superScript: true }));
    last = re.lastIndex;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

const para = (text, opts = {}) => new Paragraph({
  children: runs(text), alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, line: 276 }, ...opts,
});

function imageRun(file, widthPx) {
  const p = path.join(FIG, file);
  const buf = fs.readFileSync(p);
  const { w, h } = imageSize(buf);
  return new ImageRun({
    type: file.endsWith(".png") ? "png" : "jpg",
    data: buf,
    transformation: { width: Math.round(widthPx), height: Math.round(widthPx * h / w) },
  });
}

// PNG/JPEG dimensions without extra dependencies
function imageSize(buf) {
  if (buf[0] === 0x89) return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) };
  let i = 2;
  while (i < buf.length) {
    const marker = buf[i + 1], len = buf.readUInt16BE(i + 2);
    if (marker >= 0xc0 && marker <= 0xc3) return { h: buf.readUInt16BE(i + 5), w: buf.readUInt16BE(i + 7) };
    i += 2 + len;
  }
  throw new Error("unknown image format");
}

const caption = (label, text) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 60, after: 240 }, keepLines: true,
  children: [new TextRun({ text: label + ". ", bold: true, size: 19 }), ...runs(text, { size: 19 })],
});

const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const NO_BORDERS = { top: NONE, bottom: NONE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE };

function figure(key, file, frac, text) {
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120 },
      children: [imageRun(file, TEXT_PX * frac)] }),
    caption(refs["fig:" + key], text),
  ];
}

function figure2(key, items, text) {
  const half = Math.floor(TEXT_W / 2);
  const cell = ([file, sub], i) => new TableCell({
    width: { size: half, type: WidthType.DXA }, borders: NO_BORDERS, verticalAlign: VerticalAlign.BOTTOM,
    children: [
      new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, children: [imageRun(file, TEXT_PX / 2 - 8)] }),
      new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 40 },
        children: runs(`(${"ab"[i]}) ${sub}`, { size: 18 }) }),
    ],
  });
  return [
    new Table({ width: { size: half * 2, type: WidthType.DXA }, columnWidths: [half, half],
      borders: NO_BORDERS, rows: [new TableRow({ cantSplit: true, children: items.map(cell) })] }),
    caption(refs["fig:" + key], text),
  ];
}

// Booktabs-style table: thick rules top and bottom, thin rule under the header
function table(key, text, header, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  const thick = { style: BorderStyle.SINGLE, size: 12, color: "000000" };
  const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
  const mk = (cells, r) => new TableRow({
    cantSplit: true, tableHeader: r === 0,
    children: cells.map((c, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      shading: r === 0 ? { type: ShadingType.CLEAR, color: "auto", fill: "E8EEF4" } : undefined,
      borders: {
        top: r === 0 ? thick : NONE,
        bottom: r === 0 ? thin : r === rows.length ? thick : NONE,
        left: NONE, right: NONE,
      },
      children: [new Paragraph({
        alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, keepNext: true,
        children: runs(c, { size: 19, bold: r === 0 || undefined }),
      })],
    })),
  });
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 80 },
      children: [new TextRun({ text: refs["tab:" + key] + ". ", bold: true, size: 19 }), ...runs(text, { size: 19 })] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
      rows: [header, ...rows].map(mk) }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

// ---------------------------------------------------------------------------
// Assemble
// ---------------------------------------------------------------------------
let olCount = 0, todos = 0;
const body = [];
let sec = 0, sub = 0;
for (const b of CONTENT) {
  switch (b[0]) {
    case "h1":
      sec++; sub = 0;
      body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(`${sec}  ${b[1]}`)] }));
      break;
    case "h2":
      sub++;
      body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(`${sec}.${sub}  ${b[1]}`)] }));
      break;
    case "p": body.push(para(b[1])); break;
    // Placeholder for a result that does not exist yet; none may remain in the final version.
    case "todo":
      todos++;
      body.push(new Paragraph({ shading: { type: ShadingType.CLEAR, color: "auto", fill: "FFF2CC" }, spacing: { before: 80, after: 160 },
        children: runs("**RESULT PENDING:** " + b[1]) }));
      break;
    case "ul":
      for (const item of b[1]) body.push(para(item, { numbering: { reference: "bullets", level: 0 }, spacing: { after: 60, line: 276 } }));
      break;
    case "ol": {
      olCount++;
      for (const item of b[1]) body.push(para(item, { numbering: { reference: "numbers", level: 0, instance: olCount }, spacing: { after: 60, line: 276 } }));
      break;
    }
    case "fig": body.push(...figure(b[1], b[2], b[3], b[4])); break;
    case "fig2": body.push(...figure2(b[1], b[2], b[3])); break;
    case "table": body.push(...table(b[1], b[2], b[3], b[4], b[5])); break;
    case "refs":
      body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("References")] }));
      b[1].forEach((r, i) => body.push(new Paragraph({
        spacing: { after: 80 }, indent: { left: 500, hanging: 500 },
        children: [new TextRun(`[${i + 1}]\t`), ...runs(r)],
        tabStops: [{ type: "left", position: 500 }],
      })));
      break;
    default: throw new Error("unknown block " + b[0]);
  }
}

const authorRows = AUTHORS.map(([name, id]) => new TableRow({ children: [
  new TableCell({ width: { size: 4000, type: WidthType.DXA }, borders: NO_BORDERS,
    children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: name, size: 26 })] })] }),
  new TableCell({ width: { size: 2000, type: WidthType.DXA }, borders: NO_BORDERS,
    margins: { left: 300 },
    children: [new Paragraph({ children: [new TextRun({ text: id, size: 26, color: "444444" })] })] }),
] }));

const titlePage = [
  new Paragraph({ spacing: { before: 2400 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "From Pixels to Language", bold: true, size: 56, color: "1F3864" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200 },
    children: [new TextRun({ text: "CSE 485 / CSE 488 Deep Learning — Final Project Report", size: 28 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: "1F3864", space: 12 } },
    children: [new TextRun({ text: "Classification, Colorization and Captioning of Birds", size: 28, italics: true })] }),
  new Paragraph({ spacing: { before: 600 }, children: [] }),
  new Table({ width: { size: 6000, type: WidthType.DXA }, columnWidths: [4000, 2000], alignment: AlignmentType.CENTER,
    borders: NO_BORDERS, rows: authorRows }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 600 },
    children: [new TextRun({ text: "Ain Shams University, Faculty of Engineering", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "December 2026", size: 24, color: "444444" })] }),
  new Paragraph({ spacing: { before: 1200 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Abstract", bold: true, size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { left: 600, right: 600 }, spacing: { line: 276 },
    children: runs(ABSTRACT, { size: 21 }) }),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ children: [new TextRun({ text: "Contents", bold: true, size: 32, color: "1F3864" })], spacing: { after: 200 } }),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
];

const doc = new Document({
  creator: "Mohamed Wael Ahmed ElHadary, Kerolos Bassem, Andrea Aziz Fathy",
  title: "From Pixels to Language — Final Report",
  features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, color: "1F3864", font: FONT },
        paragraph: { spacing: { before: 360, after: 160 }, outlineLevel: 0, keepNext: true } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 26, bold: true, color: "2E5496", font: FONT },
        paragraph: { spacing: { before: 240, after: 100 }, outlineLevel: 1, keepNext: true } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } },
      titlePage: true },
    footers: {
      default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "666666" })] })] }),
      first: new Footer({ children: [new Paragraph({ children: [] })] }),
    },
    children: [...titlePage, ...body],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  if (todos) console.log(`DRAFT: ${todos} results still pending`);
  console.log(`wrote ${OUT} (${(buf.length / 1e6).toFixed(1)} MB)`);
});
