import os

def get_train_dataset_paths():
    path = r'C:\Users\waths\Downloads\Fundus_to_Binary'
    fundus_images_path = os.path.join(
        path, 'DATABASE', 'Database_For_Practical_Part',
        'For Designing', 'Fundus images for Designing'
    )

    ground_truth_path = os.path.join(
        path, 'DATABASE', 'Database_For_Practical_Part',
        'For Designing', 'Ground Truths For Designing'
    )

    return fundus_images_path, ground_truth_path

def get_img_lists (fundus_images_path, ground_truth_path):
    fundus_img_org = os.listdir(fundus_images_path)  #get the names of all files and folders inside your fundus image directory

    fundus_img_list = [os.path.join(fundus_images_path, i) for i in fundus_img_org ]
    ground_truth_list = [os.path.join(ground_truth_path,i) for i in fundus_img_org]

    return fundus_img_list, ground_truth_list

def get_training_data():
    fundus_images_path, ground_truth_path = get_train_dataset_paths()
    fundus_img_list, ground_truth_list = get_img_lists(fundus_images_path, ground_truth_path)

    return fundus_img_list, ground_truth_list


def get_validation_dataset_paths():
    path = r'C:\Users\waths\Downloads\Fundus_to_Binary'
    fundus_images_path = os.path.join(
        path, 'DATABASE', 'Database_For_Practical_Part',
        'For Validation', 'Foundus Images For Validation'
    )

    ground_truth_path = os.path.join(
        path, 'DATABASE', 'Database_For_Practical_Part',
        'For Validation', 'Ground Truth For Validation'
    )

    return fundus_images_path, ground_truth_path

def get_validation_img_lists(fundus_images_path, ground_truth_path):

    fundus_img_org = os.listdir(fundus_images_path)  #get the names of all files and folders inside your fundus image directory

    fundus_img_list = [os.path.join(fundus_images_path, i) for i in fundus_img_org ]
    ground_truth_list = [os.path.join(ground_truth_path,i) for i in fundus_img_org]

    return fundus_img_list, ground_truth_list

def get_validation_data():

    fundus_images_path, ground_truth_path = get_validation_dataset_paths()
    fundus_img_list, ground_truth_list = get_validation_img_lists(fundus_images_path, ground_truth_path)

    return fundus_img_list, ground_truth_list




