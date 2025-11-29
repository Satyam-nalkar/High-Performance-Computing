#include <iostream>
#include <fstream>
#include <mpi.h>
#include <vector>
#include <algorithm>
using namespace std;

// QuickSort functions
int partition(vector<double>& A, int start, int end) {
    double pivot = A[end];
    int i = start - 1;
    for (int j = start; j < end; j++) {
        if (A[j] <= pivot) {
            i++;
            swap(A[i], A[j]);
        }
    }
    swap(A[i + 1], A[end]);
    return i + 1;
}

void quickSort(vector<double>& A, int start, int end) {
    if (start < end) {
        int index = partition(A, start, end);
        quickSort(A, start, index - 1);
        quickSort(A, index + 1, end);
    }
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    vector<double> big_data;
    int total_size = 0;

    // Rank 0 reads input file
    if (rank == 0) {
        ifstream infile("input.txt");
        if (!infile) {
            cerr << "Error: Cannot open input.txt" << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        double num;
        while (infile >> num)
            big_data.push_back(num);
        infile.close();
        total_size = big_data.size();
        cout << "Total numbers read: " << total_size << endl;
    }

    // Broadcast total_size to all processes
    MPI_Bcast(&total_size, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Determine counts and displacements for each process
    vector<int> counts(size), displs(size);
    int base = total_size / size;
    int rem = total_size % size;
    for (int i = 0; i < size; i++) {
        counts[i] = base + (i < rem ? 1 : 0); 
        displs[i] = (i == 0) ? 0 : displs[i - 1] + counts[i - 1];
    }

    vector<double> local_data(counts[rank]);

    MPI_Scatterv(big_data.data(), counts.data(), displs.data(), MPI_DOUBLE, local_data.data(), counts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Each process sorts its local part
    quickSort(local_data, 0, counts[rank] - 1);


    vector<double> gathered_data;
    if (rank == 0)
        gathered_data.resize(total_size);

    MPI_Gatherv(local_data.data(), counts[rank], MPI_DOUBLE, gathered_data.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Rank 0 merges all sorted chunks
    if (rank == 0) {
        sort(gathered_data.begin(), gathered_data.end());

        ofstream outfile("output.txt");
        for (double val : gathered_data)
            outfile << val << " ";
        outfile.close();

        cout << "Sorted data written to output.txt" << endl;
    }

    MPI_Finalize();
    return 0;
}
