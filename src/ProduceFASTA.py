import os
import pickle

import sys

# DataFile = 'data/Vertebrata/FINAL.p'
# DataFile = '/home/pmillana/Desktop/new_Fish/train_1_Actinopterygii.p'
# DataFile = 'data/HBV/balanced.p'
# DataFile = 'data/Bacteria/training_bacteria.p'

DataFile = sys.argv[1]
outputdir = sys.argv[2]

data = pickle.load(open(DataFile, "rb"))
print(len(data))


d = {}

for i in range(len(data)):
    label = data[i][0]
    seq = data[i][1]
    acc = data[i][2]

    if acc in d:
        d[acc] += 1
        acc += ('_' + str(d[acc]))
    else:
        d[acc] = 1

    fasta = ('>%s\n%s\n' % (acc, seq))
    filename = os.path.join(outputdir,  'FASTA.fas')

    with open(filename, 'a') as f:
        f.write(fasta)
