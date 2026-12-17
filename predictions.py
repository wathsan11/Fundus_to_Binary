import tensorflow as tf
import importlib

import img_check
importlib.reload(img_check)
from img_check import display

def create_mask(pred_mask):

    pred_mask = tf.cast(pred_mask > 0.5, tf.float32)

    return pred_mask[0]

def show_predictions(dataset = None, model = None,  num = 1):

    if dataset:
        for image,mask in dataset.take(num):
            pred_mask = model.predict(image)
            display([image[0],mask[0],create_mask(pred_mask)])
    else:
        print("Please provide a dataset and a model to show predictions.")

