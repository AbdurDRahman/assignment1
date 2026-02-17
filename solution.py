import numpy as np
import cv2
from CCA8 import CCA
from CCA8 import logarithmic_transformation

def segmentation(image, percent):
    
    new_image = image.copy()
    v_value = np.percentile(image, percent)

    new_image[new_image < v_value] = 0
    new_image[new_image > v_value] = 255

    new_image = CCA(new_image).astype(np.uint8)

    return logarithmic_transformation(new_image)

def results(image, image_compare):
    true_value = np.sum(image == image_compare)
    false_value = np.sum(image != image_compare)

    total_pixel = 512 * 512
    accuracy = (true_value / total_pixel) * 100
    dice = (true_value) / total_pixel
    # print('----------------------------------------------')
    # print(f'True Pixels: {true_value}')
    # print(f'False Pixels: {false_value}')
    # print(f'Accuracy: {accuracy}')
    # print(f'Dice Coefficient: {dice}')
    # print('----------------------------------------------')
    return accuracy 

def read_all_images(image_names , path , get_path):
    images = []
    for name in image_names:
        images.append(cv2.resize(cv2.imread(get_path(path,name), cv2.IMREAD_GRAYSCALE),(512,512)))
    return images 

def get_normal_path(path , image_name):
    return path + image_name + ".png"

def get_disk_path(path ,image_name):
    return path + image_name + '/SoftMap/' + image_name + '_ODsegSoftmap.png'

def get_cup_path(path,image_name):
    return path + image_name + '/SoftMap/' + image_name + '_cupsegSoftmap.png'

def save_images(images , image_names , path , image_prefix):
    for i in range(0 , len(image_names)):
        cv2.imwrite(path +  image_prefix + image_names[i] + ".png" , images[i] )

def run_analysis(path , test_path , save_path , image_names , percentile_cup , percentile_disc):
    normal_images = read_all_images(image_names ,path , get_normal_path)

    disk_images_original = read_all_images(image_names , test_path , get_disk_path)
    cup_images_original = read_all_images(image_names , test_path , get_cup_path)


    output_disk_images  = []
    output_cup_images  =  [] 
    accuracies_for_disc = [] 
    accuracies_for_cup = []

    for i in range(0 , len(image_names)):
        
        output_disk_images.append(segmentation(normal_images[i],percentile_disc))
        output_cup_images.append(segmentation(normal_images[i],percentile_cup))
        accuracies_for_cup.append(results(output_cup_images[i] , cup_images_original[i]))
        accuracies_for_disc.append(results(output_disk_images[i] , disk_images_original[i]))
    
    save_images(output_disk_images , image_names , save_path , "disc_")
    save_images(output_cup_images , image_names , save_path , "cup_")

    print("average cup accuracy " , np.average(accuracies_for_cup))
    print("average disc accuracy" , np.average(accuracies_for_disc))



image_names =[
    "drishtiGS_007", "drishtiGS_013", "drishtiGS_078", "drishtiGS_091", 
    "drishtiGS_095", "drishtiGS_097", "drishtiGS_100", "drishtiGS_009", 
    "drishtiGS_072", "drishtiGS_085", "drishtiGS_093", "drishtiGS_096", 
    "drishtiGS_099"
]

glaucoma_image_names = [
    "drishtiGS_001", "drishtiGS_019", "drishtiGS_028", "drishtiGS_048", "drishtiGS_056", "drishtiGS_073", "drishtiGS_086",
    "drishtiGS_003", "drishtiGS_020", "drishtiGS_029", "drishtiGS_050", "drishtiGS_059", "drishtiGS_074", "drishtiGS_087",
    "drishtiGS_005", "drishtiGS_021", "drishtiGS_030", "drishtiGS_052", "drishtiGS_065", "drishtiGS_077",
    "drishtiGS_006", "drishtiGS_023", "drishtiGS_034", "drishtiGS_053", "drishtiGS_067", "drishtiGS_079",
    "drishtiGS_011", "drishtiGS_025", "drishtiGS_039", "drishtiGS_054", "drishtiGS_070", "drishtiGS_082",
    "drishtiGS_014", "drishtiGS_027", "drishtiGS_043", "drishtiGS_055", "drishtiGS_071", "drishtiGS_083"
]

path = "./Drishti-GS/Test/Test/Images/normal/"
test_path = "./Drishti-GS/Test/Test/Test_GT/"
path_for_glaucoma = "./Drishti-GS/Test/Test/Images/glaucoma/"

disc_percentile = 96
cup_percentile = 99 

save_path_glaucoma = "./results/glaucoma/"
save_path_normal  = "./results/normal/"
print("For Normal Images")
run_analysis(path , test_path , save_path_normal , image_names , cup_percentile , disc_percentile)
print("For Glaucoma Images")
run_analysis(path_for_glaucoma , test_path , save_path_glaucoma , glaucoma_image_names , cup_percentile , disc_percentile)









