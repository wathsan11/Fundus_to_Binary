import data_handle as dh
import tensorflow as tf


fundus_img_list_train,ground_truth_list_train = dh.get_training_data()

fundus_img_list_train_ds = tf.data.Dataset.list_files(fundus_img_list_train, shuffle=False)  #creates a TensorFlow dataset containing the filenames (paths) provided in image_list
ground_truth_list_train_ds = tf.data.Dataset.list_files(ground_truth_list_train, shuffle=False)

# for f in zip(fundus_img_list_train_ds.take(3), ground_truth_list_train_ds.take(3)):
#     print(f)

fundus_img_train_filenames = tf.constant(fundus_img_list_train)
ground_truth_train_filenames = tf.constant(ground_truth_list_train)

train_dataset = tf.data.Dataset.from_tensor_slices((fundus_img_train_filenames, ground_truth_train_filenames))

# for img,mask in train_dataset.take(1):
#     print(img, mask)