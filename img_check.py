import imageio
import matplotlib.pyplot as plt
import os

def display_traing_images(N):
    path = r'C:\Users\waths\Downloads\Fundus_to_Binary'
    fundus_images_path = os.path.join(
        path, 'DATABASE', 'Database_For_Practical_Part',
        'For Designing', 'Fundus images for Designing'
    )

    ground_truth_path = os.path.join(
        path, 'DATABASE', 'Database_For_Practical_Part',
        'For Designing', 'Ground Truths For Designing'
    )

    fundus_img_org = os.listdir(fundus_images_path)  #get the names of all files and folders inside your fundus image directory

    fundus_img_list = [os.path.join(fundus_images_path, i) for i in fundus_img_org ]
    ground_truth_list = [os.path.join(ground_truth_path,i) for i in fundus_img_org]

    # N=5
    img = imageio.imread(fundus_img_list[N])  #read the fundus image
    mask = imageio.imread(ground_truth_list[N])  #read the corresponding ground truth image

    fig,arr = plt.subplots(1,2,figsize=(14,10))
    arr[0].imshow(img)
    arr[0].set_title('Fundus Image',fontsize=20)
    arr[1].imshow(mask)
    arr[1].set_title('Ground Truth Image',fontsize=20)
    plt.show()
