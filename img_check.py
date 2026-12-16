import imageio
import matplotlib.pyplot as plt
import os
from pathlib import Path

import data_handle as dh

def display_traing_images(N):
    try:
        if isinstance(N, bool) or not isinstance(N, int):
            raise TypeError("N should be an integer")

        fundus_img_list,ground_truth_list = dh.get_training_data()
        
        if not 0<= N <= len(fundus_img_list)-1:
            raise ValueError("N should be between 0 and 99")
    
        img = imageio.imread(fundus_img_list[N])  #read the fundus image
        mask = imageio.imread(ground_truth_list[N])  #read the corresponding ground truth image

        fig,arr = plt.subplots(1,2,figsize=(14,10))
        arr[0].imshow(img)
        arr[0].set_title('Fundus Image',fontsize=20)
        arr[1].imshow(mask)
        arr[1].set_title('Ground Truth Image',fontsize=20)
        plt.show()

    except IndexError as e:
        print(f"IndexError: {e}. Please ensure N is within the valid range of available images.")

    except Exception as e:
        print(f"An error occurred: {e}")


def get_image_shape(img_path):
    try:
        path = Path(img_path)
        img = imageio.imread(path)
        return img.shape
    
    except Exception as e:
        print(f"An error occurred while getting the image shape: {e}")
        return None
