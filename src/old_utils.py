import sys
import numpy as np
import pandas as pd
import random
import torch
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset
import pickle

import pyximport 
pyximport.install()

from kmers import kmer_counts

def check_sequence(header, seq):
    """
    Adapted from VAMB: https://github.com/RasmussenLab/vamb
    
    Check that there're no invalid characters or bad format
    in the file. 
    
    Note: The GAPS ('-') that are introduced from alignment
    are considered valid characters. 
    """

    if len(header) > 0 and (header[0] in ('>', '#') or header[0].isspace()):
        raise ValueError('Bad character in sequence header')
    if '\t' in header:
        raise ValueError('tab included in header')

    basemask = bytearray.maketrans(b'acgtuUswkmyrbdhvnSWKMYRBDHV-',
                                   b'ACGTTTNNNNNNNNNNNNNNNNNNNNNN')

    masked = seq.translate(basemask, b' \t\n\r')
    stripped = masked.translate(None, b'ACGTN')
    if len(stripped) > 0:
        bad_character = chr(stripped[0])
        msg = "Invalid DNA byte in sequence {}: '{}'"
        raise ValueError(msg.format(header, bad_character))

class transition(object):
    """
    Mutate Genomic sequence using transitions only.
    :param seq: Original Genomic Sequence.
    :param threshold: probability of Transition.
    :return: Mutated Sequence.
    """

    def __init__(self, threshold):
        self.threshold = threshold
        
    def __call__(self, seq):
    
        A, C, G, T, N = ord('A'), ord('C'), ord('G'), ord('T'), ord('N')

        x = np.random.random(len(seq))
        index = np.where(x < self.threshold)[0]
        #print(index)
        mutations = {A:G, G:A, T:C, C:T, N:N}

        for i in index:
            #print(chr(seq[i]), '->', chr(mutations[seq[i]]))
            seq[i] = mutations[mutations.get(seq[i], N)]

class transversion(object):
    """
    Mutate Genomic sequence (in binary) using transversions only.
    :param seq: Original Genomic Sequence.
    :param threshold: Probability of Transversion.
    :return: Mutated Sequence.
    """
    def __init__(self, threshold):
        self.threshold = threshold
        
    def __call__(self, seq):
        A, C, G, T, N = ord('A'), ord('C'), ord('G'), ord('T'), ord('N')

        x = np.random.random(len(seq))
        index = np.where(x < self.threshold)[0]
        #print(index)

        mutations = {A:[T,C],  G:[T,C], T:[A,G], C:[A,G], N:[N]}

        for i in index:
            #print(chr(seq[i]), '->', chr(random.choice(mutations[seq[i]])))
            seq[i] = random.choice(mutations.get(seq[i], [N]))            
            
class transition_transversion(object):
    """
    Mutate Genomic sequence (in binary) using both transitions 
    and transversions.
    :param seq: Original Genomic Sequence.
    :param threshold: Probability of Transversion.
    :return: Mutated Sequence.
    """
    def __init__(self, threshold_1, threshold_2):
        self.tf1 = transition(threshold_1)
        self.tf2 = transversion(threshold_2)
        
    def __call__(self, seq):

        self.tf1(seq)
        self.tf2(seq)
        
def SummaryFasta(fname, GT_file=None):
    lines = list()
    seq_id = ""
    names, lengths = [], []
    ground_truth = None
    cluster_dis = None

    if GT_file: 
        ground_truth = []
        df = pd.read_csv(GT_file, sep='\t')
        GT_dict = dict(zip(df.sequence_id, df.cluster_id))
        cluster_dis = df['cluster_id'].value_counts().to_dict()

    for line in open(fname, "rb"):

        if line.startswith(b'#'):
            pass

        elif line.startswith(b'>'):
            if seq_id != "":
                seq = bytearray().join(lines)

                if (GT_file and not seq_id in GT_dict):
                    raise ValueError('Check GT for sequence {}'.format(seq_id))

                check_sequence(seq_id, seq)
                names.append(seq_id)  #seq_id
                lengths.append(len(seq))

                if GT_file:
                    ground_truth.append(GT_dict[seq_id])

                lines = []
                seq_id = line[1:-1].decode()  # Modify this according to your labels. 
            
            seq_id = line[1:-1].decode()
        
        else:
            lines += [line.strip()]
  
    if (GT_file and not seq_id in GT_dict):
        raise ValueError('Check GT for sequence {}'.format(seq_id))

    seq = bytearray().join(lines)
    check_sequence(seq_id, seq)
    names.append(seq_id[1:-1]) #seq_id[1:-1]
    lengths.append(len(seq))

    if GT_file:
        ground_truth.append(GT_dict[seq_id])

    return names, lengths, ground_truth, cluster_dis


def kmersFasta(fname,k=6, transform=None):
    lines = list()
    seq_id = ""
    names, kmers = [], []

    for line in open(fname, "rb"):
        if line.startswith(b'#'):
            pass

        elif line.startswith(b'>'):
            if seq_id != "":
                seq = bytearray().join(lines)
                names.append(seq_id)  #seq_id
                            
                if transform:
                    transform(seq)
                    
                counts = np.ones(4**k, dtype=np.int32)
                kmer_counts(seq, k, counts)
                kmers.append(counts / np.sum(counts))
                
                lines = []
                seq_id = line[1:-1].decode()  # Modify this according to your labels.  
            seq_id = line[1:-1].decode()
        
        else:
            lines += [line.strip()]
  
    seq = bytearray().join(lines)
    names.append(seq_id[1:-1]) #seq_id[1:-1]
    if transform:
        transform(seq)
        
    counts = np.ones(4**k, dtype=np.int32)
    kmer_counts(seq, k, counts)
    kmers.append(counts / np.sum(counts))

    return names, np.array(kmers)


def AugmentFasta(sequence_file, n_mimics, k=6, GT_file=None):

    
    contig_names, contig_lengths, gt, summary = SummaryFasta(sequence_file, GT_file)
    unique_labels = sorted(list(set(gt)))
    
    train_features = []

    #sys.stdout.write(f'\r............computing augmentations (0/{n_mimics})................')
    #sys.stdout.flush()

    _, t_norm = kmersFasta(sequence_file, k=k, transform=None)
    t_norm.resize(t_norm.shape[0],1,t_norm.shape[1])

    #sys.stdout.write(f'\r............computing augmentations (1/{n_mimics})................')
    #sys.stdout.flush() 

    _, t_mutated = kmersFasta(sequence_file, k=k, transform=transition(1e-4))
    t_mutated.resize(t_mutated.shape[0], 1, t_mutated.shape[1])
    train_features.extend(np.concatenate((t_norm, t_mutated), axis=1))
    
    #sys.stdout.write(f'\r............computing augmentations (2/{n_mimics})................')
    #sys.stdout.flush()

    _, t_mutated = kmersFasta(sequence_file, k=k, transform=transversion(0.5e-4))
    t_mutated.resize(t_mutated.shape[0], 1, t_mutated.shape[1])
    train_features.extend(np.concatenate((t_norm, t_mutated), axis=1))
        
    for j in range(n_mimics-2):
        #sys.stdout.write(f'\r............computing augmentations ({3+j}/{n_mimics})................')
        #sys.stdout.flush()
        _, t_mutated = kmersFasta(sequence_file, k=k, transform=transition_transversion(1e-4, 0.5e-4))
        t_mutated.resize(t_mutated.shape[0], 1, t_mutated.shape[1])
        train_features.extend(np.concatenate((t_norm, t_mutated), axis=1))        

    x_train = np.array(train_features).astype('float32')
    x_test = np.reshape(t_norm, (-1, t_norm.shape[-1])).astype('float32')

    # scaling the data.
    scaler = StandardScaler()
    scaler.fit(x_test)

    x_train_1 = scaler.transform(x_train[:, 0, :])
    x_train_2 = scaler.transform(x_train[:, 1, :])
    x_test = scaler.transform(x_test)

    x_train[:, 0, :] = x_train_1
    x_train[:, 1, :] = x_train_2
    
    y_test = np.array(list(map(lambda x: unique_labels.index(x), gt)))  # True labels

    #print(x_train.shape)
    #print(x_test.shape)
    
    #Save data
    #print('......saving mutated pairs.....')
    data = (x_train, x_test, y_test)
    with open('../testing_data.p', 'wb') as f:
        pickle.dump(data, f)
    
    return x_train

class AugmentedDataset(Dataset):
    """ 
    Dataset creation directly from fasta file.
    """

    def __init__(self, data):
        """
        : data: (numpy array) of size [:,2,:]
        """
        self.data = data

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        sample = {'true': self.data[idx, 0, :], 'modified': self.data[idx, 1, :]}  #<--- We can enforce the prediction of same vector
        return sample

class SequenceDataset(Dataset):
    """ Dataset creation directly from fasta file"""
    
    def __init__(self, fasta_file, k=6, transform=None, GT_file=None):
        """ Args:
            fasta_file (string): Path to te fasta file
            transform (callable, optional): Optional transform to be applied on a 
                                            sequence. Function computing the mimics 
        """
        self.names, self.lengths, self.GT, self.cluster_dis = SummaryFasta(fasta_file, GT_file)
        _, self.kmers = kmersFasta(fasta_file, k, transform)

        # scaling the data.
        scaler = StandardScaler()
        self.kmers = scaler.fit_transform(self.kmers)

        
    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        if self.GT:           
            sample = {'kmer':self.kmers[idx,:],'name':self.names[idx], 'cluster_id':self.GT[idx]}
        else:
            sample = {'kmer':self.kmers[idx,:],'name':self.names[idx]}
            
        return sample

def create_dataloader(sequence_file, n_mimics, k=6, batch_size=512, GT_file=None):

    train_data = AugmentFasta(sequence_file, n_mimics, k=k, GT_file=GT_file)
    training_set = AugmentedDataset(train_data)
    batch_size = 512
    return DataLoader(training_set, batch_size=batch_size, shuffle=True, num_workers=4)


def cluster_acc(y_true, y_pred):
    """
    Calculate clustering accuracy. Require scikit-learn installed
    :param y_true: true labels, numpy.array with shape `(n_samples,)`
    :param y_pred: predicted labels, numpy.array with shape `(n_samples,)`
    :return:  accuracy, in [0,1]
    """

    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    # print(w)
    ind = linear_sum_assignment(w.max() - w)
    ind = np.asarray(ind)
    ind = np.transpose(ind)
    return ind, sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size