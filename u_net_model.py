import tensorflow as tf
from tensorflow.keras.layers import Input,Conv2D
import u_net_blocks as blocks

def u_net_model(input_size = (96,128,3),n_filters = 32, n_classes = 1):

    inputs = Input(input_size)

    # Encoder
    c_block1 = blocks.conv_block(inputs = inputs,n_filters = n_filters)

    c_block2 = blocks.conv_block(inputs = c_block1[0],n_filters = n_filters*2)
    c_block3 = blocks.conv_block(inputs = c_block2[0],n_filters = n_filters*4)
    c_block4 = blocks.conv_block(inputs = c_block3[0],n_filters = n_filters*8,dropout_prob = 0.3)

     # Bottleneck
    c_block5 = blocks.conv_block(inputs = c_block4[0],n_filters = n_filters*16,dropout_prob = 0.3,max_pooling = False)

    # Decoder
    u_block6 = blocks.up_sampling_block(expansive_input = c_block5[0], contractive_input = c_block4[1], n_filters = n_filters*8)
    u_block7 = blocks.up_sampling_block(expansive_input = u_block6, contractive_input = c_block3[1], n_filters = n_filters*4)
    u_block8 = blocks.up_sampling_block(expansive_input = u_block7, contractive_input = c_block2[1], n_filters = n_filters*2)
    u_block9 = blocks.up_sampling_block(expansive_input = u_block8, contractive_input = c_block1[1], n_filters = n_filters)

    conv9 = Conv2D(n_filters,kernel_size=3,activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(u_block9)
    conv10 = Conv2D(n_classes,kernel_size=1,activation = 'sigmoid')(conv9 )

    model = tf.keras.Model(inputs = inputs, outputs = conv10)

    return model







