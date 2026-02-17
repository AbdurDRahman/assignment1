import numpy as np 
import cv2  

    
def CreateCCA(image):
    
    rows , columns = np.size(image,0) , np.size(image,1)
    cca_img = np.zeros((rows,columns),int)
        
    start_val = 1
    equalancyTable = {} 
    
    def checkforCCA(i,j):
        
        nonlocal cca_img 
        nonlocal start_val 
        nonlocal equalancyTable 
        
        neighbors = [
        ]
        if(i-1 > 0):
            neighbors.append(cca_img[i-1][j])
            if(j-1 > 0):
                neighbors.append(cca_img[i-1][j-1])
            if(j+1 < columns):
                neighbors.append(cca_img[i-1][j+1])
            
        if(j-1 > 0):
                neighbors.append(cca_img[i][j-1])
    
        labels = [L for L in neighbors if L != 0]
        if(len(labels) == 0):
            cca_img[i][j] =  start_val 
            start_val += 1
        else:
            val = min(labels)
            
            while(equalancyTable.get(val) != None):
                val = equalancyTable.get(val) 
            
            for L in labels :
                if(L == val): continue 
            
                if(equalancyTable.get(L) == None):
                    equalancyTable[L] = val 
                    continue 
                temp_val = L 
                
                while(equalancyTable.get(temp_val) != None):
                    if(equalancyTable[temp_val] == val): break   
                    val = min(val , temp_val)
                    temp_val = equalancyTable[temp_val]
                
                equalancyTable[max(val , temp_val)] = min(val , temp_val)
                

            cca_img[i][j] = val



    
    def getCCA():
        return cca_img , equalancyTable 
    
    return checkforCCA , getCCA 

def normalizeEqalencyTable(equalencyTable):
    
    def normalize(key):
    
        while equalencyTable.get(key) != None:
            key = equalencyTable[key]
    
        return key 
    
    newEqualencyTable = {}
    
    for key  in equalencyTable:
        newEqualencyTable[key] = normalize(equalencyTable[key])
    
    return newEqualencyTable 

def CCA(image):
    
    CheckCCA , getCCA = CreateCCA(image) 
    rows, columns = np.size(image , 0) , np.size(image , 1) 

    
    for i in range (0,rows):
        for j in range (0,columns):
            
            if(image[i][j] != 0) :
                CheckCCA(i,j)
    
    ccaVector , eqalancyTable = getCCA()
    eqalancyTable  = normalizeEqalencyTable(eqalancyTable) 

    
    for i in range (0 , rows):
        for j in range (0 , columns):
            if(ccaVector[i][j] != 0):
                ccaVector[i][j] = eqalancyTable.get(ccaVector[i][j],ccaVector[i][j])
    
    return ccaVector

def logarithmic_transformation(image):

    img_float = image.astype(float)

    log_transformed = np.log1p(img_float) 
    max_pixel_val = np.max(log_transformed)
    
    c = 255 / max_pixel_val

    normalized_image = c * log_transformed
    output_image = normalized_image.astype(np.uint8)
    
    return output_image


#testing
def main():
    
    
    image_files = [
    "drishtiGS_008.png", "drishtiGS_017.png", "drishtiGS_018.png", 
    "drishtiGS_033.png", "drishtiGS_035.png", "drishtiGS_036.png", 
    "drishtiGS_037.png", "drishtiGS_041.png", "drishtiGS_042.png", 
    "drishtiGS_046.png", "drishtiGS_047.png", "drishtiGS_057.png", 
    "drishtiGS_089.png", "drishtiGS_090.png", "drishtiGS_092.png", 
    "drishtiGS_094.png", "drishtiGS_098.png", "drishtiGS_101.png"
    ]
    path = "./Drishti-GS/Training/Training/Images/NORMAL/"

    for file in image_files:
        image = cv2.imread(path + file , cv2.IMREAD_GRAYSCALE)
        _, thresh = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
        print(f"Built in CCA :{num_labels}" , f"My implementation: {len(np.unique(CCA(thresh)))}")

# main()