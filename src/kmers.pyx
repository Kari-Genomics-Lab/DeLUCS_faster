#cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
cpdef void kmer_counts(unsigned char[::1] seq, int k, int[::1] counts):
    """
    Adapted from VAMB: https://github.com/RasmussenLab/vamb

    seq is expected to be np.uint8 of bytevalues of the contig.
    Only values  64, 67, 71, 84 (A, C, G, T) are accepted, all 
    others are skipped. The counts vector is expected to be an 
    array of 4^k 32-bit integers with value 0.
    """

    cdef unsigned int k_mer = 0
    cdef int bp, bp_code, i
    cdef int countdown = k-1
    cdef int contiglength = len(seq)
    cdef int size = (1 << (2 * k)) - 1

    cdef unsigned int* encoding = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 0, 4, 1, 4, 4, 4, 2, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                   4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]

    for i in range(contiglength):
        bp = seq[i]
        bp_code = encoding[bp]

        if bp_code == 4:
            countdown = k

        k_mer = ((k_mer << 2) | bp_code) & size

        if countdown == 0:
            counts[k_mer] += 1
        else:
            countdown -= 1
