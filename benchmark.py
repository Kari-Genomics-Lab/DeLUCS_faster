import sys
sys.path.append('src/')


import subprocess

commands = {"test_1": "python DeLUCS.py --n_epochs=60 --sequence_file=data/New_Datasets/Vertebrata.fas --GT_file=data/New_Datasets/Vertebrata_GT.tsv --n_clusters=5",
            "test_2": "python DeLUCS.py --n_epochs=60 --sequence_file=data/New_Datasets/Actinopterygii.fas --GT_file=data/New_Datasets/Actinopterygii_GT.tsv --n_clusters=3 --n_mimics=8" ,
            "test_3": "python DeLUCS.py --n_epochs=100 --sequence_file=data/New_Datasets/Neopterygii.fas --GT_file=data/New_Datasets/Neopterygii_GT.tsv --n_clusters=6",
            "test_4": "python DeLUCS.py --n_epochs=100 --sequence_file=data/New_Datasets/Ostariophysi.fas --GT_file=data/New_Datasets/Ostariophysi_GT.tsv --n_clusters=3 --n_mimics=8",
            "test_5": "python DeLUCS.py --n_epochs=100 --sequence_file=data/New_Datasets/Cypriniformes.fas --GT_file=data/New_Datasets/Cypriniformes_GT.tsv --n_clusters=7 --n_mimics=8",
            "test_6": "python DeLUCS.py --n_epochs=100 --sequence_file=data/New_Datasets/Cyprinidae.fas --GT_file=data/New_Datasets/Cyprinidae_GT.tsv --n_clusters=12 --n_mimics=8",
            "test_7": "python DeLUCS.py --n_epochs=100 --sequence_file=data/New_Datasets/Bacteria.fas --GT_file=data/New_Datasets/Bacteria_GT.tsv --n_clusters=8",
            "test_8": "python DeLUCS.py --n_epochs=100 --sequence_file=data/New_Datasets/Proteobacteria.fas --GT_file=data/New_Datasets/Proteobacteria_GT.tsv --n_clusters=4",
            "test_9": "python DeLUCS.py --n_epochs=20 --sequence_file=data/New_Datasets/Dengue.fas --GT_file=data/New_Datasets/Dengue_GT.tsv --n_clusters=4",
            "test_11":"python DeLUCS.py --n_epochs=20 --sequence_file=data/New_Datasets/HBV.fas --GT_file=data/New_Datasets/HBV_GT.tsv --n_clusters=6",
            "test_10":"python DeLUCS.py --n_epochs=20 --sequence_file=data/New_Datasets/Influenza-A.fas --GT_file=data/New_Datasets/Influenza-A_GT.tsv --n_clusters=5" }


for test in commands:
    print(test)
    for i in range(10):
        process = subprocess.call(commands[test].split(' '))

