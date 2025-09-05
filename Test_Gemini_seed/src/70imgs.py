import numpy as np
from cub200_local import load_cub_2011_train_test_as_numpy

# # Load dataset
train_images, train_labels_full, train_labels_weak, test_images, test_labels_full, test_labels_weak, data_df= load_cub_2011_train_test_as_numpy()
# weak_class_names = data_df.drop_duplicates('suffix')['suffix'].tolist()

# List id muốn gán
support_ids = [26,105,135,273,380,400,496,557,585,612,641,689,795,835,893,957,
               1017,1072,1135,1303,1341,1370,1430,1462,1556,1658,1731,1809,2008,
               2087,2128,2222,2267,2328,2467,2510,2538,2565,2596,2630,2664,2726,
               2748,2779,2812,2843,2958,3005,3051,3084,3106,3144,3169,3219,3251,
               3286,3346,3379,4000,4055,4179,4230,4428,4476,4525,4725,5468,5535,
               5607,5792,5990] 
labels = ["Albatross","Ani","Auklet","Blackbird","Bobolink","Bunting","Cardinal","Catbird","Chat","Towhee","Widow",
          "Cormorant","Cowbird","Creeper","Crow","Cuckoo","Finch","Flicker","Flycatcher","Frigatebird","Fulmar","Gadwall",
          "Goldfinch","Grackle","Grebe","Grosbeak","Guillemot","Gull","Hummingbird","Violetear","Jaeger","Jay","Junco","Kingbird",
          "Kingfisher","Kittiwake","Lark","Loon","Mallard","Meadowlark","Merganser","Mockingbird","Nighthawk","Nutcracker","Nuthatch",
          "Oriole","Ovenbird","Pelican","Pewee","Sayornis","Pipit","Will","Puffin","Raven","Redstart","Geococcyx","Shrike","Sparrow",
          "Starling","Swallow","Tanager","Tern","Thrasher","Vireo","Warbler","Waterthrush","Waxwing","Woodpecker","Wren","Yellowthroat"]  

# Ghép id với label thành dict
support_info = [{"id": i, "label": l} for i, l in zip(support_ids, labels)]

# Lưu ra npy
np.save("support_manual.npy", support_info)

print("Saved to support_manual.npy")

# # In ra toàn bộ thông tin
# print("Nội dung file support_manual.npy:")
# for item in support_info:
#     print(item)

