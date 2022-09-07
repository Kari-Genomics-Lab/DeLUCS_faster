import pandas as pd 
import pickle 
import os
import sys


DataFile = sys.argv[1]
outputdir = sys.argv[2]

data = pickle.load(open(DataFile, "rb"))
print(len(data))

d = {}

GT_dict = {'sequence_id':[],'cluster_id':[]}


for i in range(len(data)):
    label = data[i][0]
    seq = data[i][1]
    acc = data[i][2]

    if acc in d:
        d[acc] += 1
        acc += ('_' + str(d[acc]))
    else:
        d[acc] = 1

    GT_dict['sequence_id'].append(acc)
    GT_dict['cluster_id'].append(label)

data = pd.DataFrame.from_dict(GT_dict)
filename = outputdir + '/GT.tsv'
data.to_csv(filename, sep='\t')                       
