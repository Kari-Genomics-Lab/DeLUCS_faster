import argparse
from src import old_models as models
import numpy as np
import pandas as pd
from src.old_utils import cluster_acc
import argparse
import torch
from scipy import stats

def weights_init(m):
    """
    Kaiming initialization of the weights
    :param m: Layer
    :return:
    """
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.kaiming_normal_(m.weight)
        torch.nn.init.zeros_(m.bias)
          

def run(args):

    model = models.IID_model(args)
    model.build_dataloader()
    
    y_true = model.GT
    unique_labels = list(np.unique(y_true))
    numClasses = len(unique_labels)
    y = np.array(list(map(lambda x: unique_labels.index(x), y_true)))
    ACC, predictions, LOSS = [], [], []
    #print(args['n_voters'])
    for voter in range(args['n_voters']):
        #print(f"\r........... Training Model ({voter+1}/{ args['n_voters']})................")
        model.net.apply(weights_init)
        model.epoch = 0
        model_loss = []
        LOSS.append([])

        for i in range(args['n_epochs']):
            loss = model.unsupervised_training_epoch()
            LOSS[voter].append(loss)
                   

        length = len(model.names)
        y_pred, probabilities, latent = model.predict()
        y_pred = y_pred.astype(np.int32)

        # HUNGARIAN
        ind, acc = cluster_acc(y, y_pred)
        print(acc, end=" ")

        d = {}
        for i, j in ind:
            d[i] = j

        for i in range(y_pred.shape[0]):  # we do this for each sample or sample batch
            y_pred[i] = d[y_pred[i]]

        predictions.append(y_pred)

    predictions = np.array(predictions)
    mode, counts = stats.mode(predictions, axis=0)

    w = np.zeros((numClasses, numClasses), dtype=np.int64)
    for i in range(y_pred.shape[0]):
        w[y[i], mode[0][i]] += 1
    print(np.sum(np.diag(w) / np.sum(w)))
    
    LOSS = np.asarray(LOSS)
    np.savetxt("old_foo.tsv", LOSS, delimiter="\t")

    

def main():
    parser= argparse.ArgumentParser()
    parser.add_argument('--sequence_file', action='store',type=str)
    parser.add_argument('--n_clusters', action='store',type=int,default=5)
    parser.add_argument('--n_epochs', action='store',type=int,default=1)
    parser.add_argument('--n_mimics', action='store',type=int,default=3)
    parser.add_argument('--batch_sz', action='store',type=int,default=512)
    parser.add_argument('--GT_file', action='store',type=str,default=None)
    parser.add_argument('--k', action='store',type=int,default=6)
    parser.add_argument('--model_size', action='store',type=str,default="medium")
    parser.add_argument('--optimizer', action='store',type=str,default="Adam")
    parser.add_argument('--lambda', action='store',type=float, default=2.8)
    parser.add_argument('--noise', action='store',type=int,default=0)
    parser.add_argument('--lr', action='store',type=float,default=8.e-5)
    parser.add_argument('--n_voters', action='store',type=int,default=5)

    args = vars(parser.parse_args())
    run(args)


if __name__ == '__main__':
    main()