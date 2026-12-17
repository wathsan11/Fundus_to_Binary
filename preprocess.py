import tensorflow as tf


def process_path(fundus_img_path,ground_truth_path):
    img = tf.io.read_file(fundus_img_path)  #read the fundus image
    img = tf.image.decode_png(img, channels=3)  #decode the fundus image
    img = tf.image.convert_image_dtype(img, tf.float32)  #convert the fundus image to float32

    mask = tf.io.read_file(ground_truth_path)  #read the corresponding ground truth image
    mask = tf.image.decode_png(mask, channels=1)  #decode the ground truth  
    mask = tf.image.convert_image_dtype(mask, tf.float32)  #convert the ground truth to float32
    return img, mask

def preprocess(image, mask):
    input_image = tf.image.resize(image,(256,256),method="nearest")  #resize the fundus image to 96x128
    input_mask = tf.image.resize(mask,(256,256),method="nearest")  #resize the ground truth to 96x128
    return input_image, input_mask



