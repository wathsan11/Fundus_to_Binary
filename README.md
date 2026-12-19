# Fundus-to-Binary

Automated retinal blood-vessel segmentation from fundus images using a Keras U-Net model.

This project preprocesses retinal fundus photographs and converts the trained model's probability output into binary vessel masks. It includes a Jupyter notebook workflow, reusable Python modules, and TensorFlow Keras checkpoints saved at 25-epoch intervals.

## Project Overview

The goal of this project is to identify retinal blood vessels in a fundus photograph and produce a binary segmentation mask. The fundus image is used as the model input, while the ground-truth image shows the vessel map that the U-Net learns to reproduce.

![Fundus image and corresponding ground-truth vessel mask](assets/fundus-ground-truth-example.png)

Once trained, the model takes a new retinal image and predicts vessel locations. This can support retinal-image analysis and medical imaging research, but it is not a clinical diagnosis system.

## Features

- U-Net segmentation architecture with encoder, bottleneck, decoder, and skip connections
- TensorFlow data pipelines for paired fundus images and ground-truth masks
- 256 x 256 RGB image preprocessing
- Binary-cross-entropy training with Adam optimization
- Epoch checkpoints every 25 epochs
- Prediction visualization for original image, ground truth, and generated mask
- Training and validation accuracy plotting

## Repository Structure

```text
Fundus_to_Binary/
|-- u_net.ipynb               # Main training and prediction notebook
|-- u_net_model.py            # U-Net model definition
|-- u_net_blocks.py           # Encoder and decoder building blocks
|-- split_config.py           # TensorFlow train/validation dataset setup
|-- data_handle.py            # Dataset path and file-list helpers
|-- preprocess.py             # PNG loading and image/mask resizing
|-- custom_callback.py        # 25-epoch checkpoint callback
|-- predictions.py            # Mask generation and visualization
|-- img_check.py              # Dataset and prediction display helpers
|-- fundus_unet_200.keras     
|-- unet_checkpoint_epoch_*.keras
|-- requirements.txt          # Recorded Python environment dependencies
|-- DATABASE/
|   |-- Database_For_Practical_Part/
|   `-- Images_ For_Preliminary_Part/
`-- LICENSE
```

## Model

The default U-Net accepts RGB tensors with shape `(256, 256, 3)`.

### U-Net Architecture

![U-Net architecture](assets/unet-architecture.png)

- Encoder filter widths: 32, 64, 128, 256
- Bottleneck filter width: 512
- Decoder skip connections use transposed convolutions
- Dropout is applied in the deeper encoder blocks
- Output: one-channel sigmoid mask
- Pixels with probability greater than `0.5` are treated as vessel pixels

## Dataset

The practical dataset contains:

| Split | Fundus images | Ground-truth masks |
|---|---:|---:|
| Training | 200 | 200 |
| Validation | 100 | 100 |

The expected layout is:

```text
DATABASE/
`-- Database_For_Practical_Part/
    |-- For Designing/
    |   |-- Fundus images for Designing/
    |   `-- Ground Truths For Designing/
    `-- For Validation/
        |-- Foundus Images For Validation/
        `-- Ground Truth For Validation/
```

Fundus filenames and mask filenames must match. The PNG files are loaded with TensorFlow and resized to `256 x 256`.

> Dataset access: the current path helpers use absolute Windows paths from the original development machine. Update `path` in `data_handle.py` if the repository is placed elsewhere or used on another operating system.

## Installation

Python 3.13 is used in the recorded virtual environment. TensorFlow compatibility depends on the platform and Python version, so installing a TensorFlow-supported Python version is recommended.

From the repository root:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install tensorflow numpy matplotlib imageio pillow jupyter
```

The repository also provides a frozen environment snapshot:

```powershell
python -m pip install -r requirements.txt
```

## Usage

### Open the notebook

```powershell
jupyter notebook u_net.ipynb
```

Run the cells in order. The notebook covers dataset visualization, preprocessing, model construction, training, validation prediction, accuracy plots, and loading saved checkpoints.

### Train from Python

```python
import split_config
import tensorflow as tf

from u_net_model import u_net_model

train_dataset = split_config.processed_train_img_ds.cache().shuffle(200).batch(8)
val_dataset = split_config.processed_val_img_ds.cache().shuffle(200).batch(8)

model = u_net_model((256, 256, 3))
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=200,
)

model.save("fundus_unet_200.keras")
```

The `CustomModelCheckpoint` callback saves a checkpoint after every 25th epoch:

```python
from custom_callback import CustomModelCheckpoint

checkpoint = CustomModelCheckpoint(
    filepath="unet_checkpoint.keras",
    save_best_only=False,
    save_weights_only=False,
    save_freq="epoch",
)
```

Available checkpoint files:

- `unet_checkpoint_epoch_25.keras`
- `unet_checkpoint_epoch_50.keras`
- `unet_checkpoint_epoch_75.keras`
- `unet_checkpoint_epoch_100.keras`
- `unet_checkpoint_epoch_125.keras`
- `unet_checkpoint_epoch_150.keras`
- `fundus_unet_200.keras`

## Generate Predictions

```python
import tensorflow as tf
import split_config
from predictions import show_predictions

model = tf.keras.models.load_model("fundus_unet_200.keras")
validation_dataset = (
    split_config.processed_val_img_ds
    .cache()
    .shuffle(200)
    .batch(8)
)

show_predictions(dataset=validation_dataset, model=model, num=3)
```

This displays the fundus image, ground-truth mask, and thresholded predicted mask for each selected sample.

## Reproducibility

The notebook enables deterministic TensorFlow operations and sets the random seed:

```python
tf.keras.utils.set_random_seed(1)
tf.config.experimental.enable_op_determinism()
```

GPU support can vary by TensorFlow and CUDA/cuDNN versions. CPU execution is sufficient for small validation runs, while training is faster with a compatible GPU.

## Training Results

The 150-epoch training run showed rapidly increasing accuracy in the first 40 epochs, followed by gradual improvement and stable validation performance.

![Training and validation accuracy](assets/training-validation-accuracy.png)

### Model Selection Based on Training and Validation Accuracy

The graph shows training and validation accuracy over 150 epochs. Both increase rapidly at first, indicating that the model is learning segmentation patterns from the training data.

After approximately 50 epochs, validation accuracy plateaus at around 97.8%, while training accuracy continues to rise. This growing gap suggests that additional training does not improve validation accuracy and may increase overfitting.

Checkpoints were saved every 25 epochs. The epoch-50 checkpoint was selected for further evaluation because it offers a strong validation accuracy while keeping the gap between training and validation accuracy relatively small. It was loaded and used to generate predictions on the validation dataset, which contains images not used for training.

## Prediction Example

The prediction below was generated using the selected epoch-50 checkpoint. It shows the fundus image, its ground-truth vessel mask, and the model's predicted binary mask.

![Fundus image, ground truth, and predicted vessel mask](assets/fundus-prediction-example.png)

## License

This project is licensed under the [MIT License](LICENSE).
