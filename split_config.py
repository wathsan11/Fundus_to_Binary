import importlib

import data_handle as dh
import preprocess as pp
import tensorflow as tf

importlib.reload(pp)
importlib.reload(dh)


#Get the file paths of training fundus images and their corresponding ground-truth masks
fundus_img_list_train,ground_truth_list_train = dh.get_training_data()

#Convert the Python lists of file paths into TensorFlow datasets.
fundus_img_list_train_ds = tf.data.Dataset.list_files(fundus_img_list_train, shuffle=False)  #creates a TensorFlow dataset containing the filenames (paths) provided in image_list
ground_truth_list_train_ds = tf.data.Dataset.list_files(ground_truth_list_train, shuffle=False)

# for f in zip(fundus_img_list_train_ds.take(3), ground_truth_list_train_ds.take(3)):
#     print(f)

#Convert the Python lists of filenames into TensorFlow string tensors.
fundus_img_train_filenames = tf.constant(fundus_img_list_train)
ground_truth_train_filenames = tf.constant(ground_truth_list_train)

#Create a single TensorFlow dataset containing paired filenames.
train_dataset = tf.data.Dataset.from_tensor_slices((fundus_img_train_filenames, ground_truth_train_filenames))

# for img,mask in train_dataset.take(1):
#     print(img, mask)

#Load and decode the actual fundus images and ground-truth masks.
train_img_ds = train_dataset.map(pp.process_path)

#Apply preprocessing to every image-mask pair.
processed_train_img_ds = train_img_ds.map(pp.preprocess)

###validation dataset

fundus_img_list_val,ground_truth_list_val = dh.get_validation_data()

fundus_img_list_val_ds = tf.data.Dataset.list_files(fundus_img_list_val, shuffle=False)
ground_truth_list_val_ds = tf.data.Dataset.list_files(ground_truth_list_val, shuffle=False)

fundus_img_val_filenames = tf.constant(fundus_img_list_val)
ground_truth_val_filenames = tf.constant(ground_truth_list_val)

val_dataset = tf.data.Dataset.from_tensor_slices((fundus_img_val_filenames, ground_truth_val_filenames))

val_img_ds = val_dataset.map(pp.process_path)
processed_val_img_ds = val_img_ds.map(pp.preprocess)


