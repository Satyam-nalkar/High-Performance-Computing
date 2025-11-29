#include <iostream>
#include <fstream>
#include <mpi.h>
#include <vector>
using namespace std;

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = 0, m = 0;   // n = rows, m = cols
    vector<double> matrix;
    vector<double> vec;

    // Rank 0 reads from input file
    if (rank == 0) {
        ifstream infile("input.txt");
        if (!infile) {
            cerr << "Error: cannot open input.txt\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        infile >> n >> m;  // first two numbers = dimensions
        matrix.resize(n * m);
        for (int i = 0; i < n * m; i++)
            infile >> matrix[i];
        
        vec.resize(m);
        for (int i = 0; i < m; i++)
            infile >> vec[i];
        
        infile.close();
        // cout << "Matrix " << n << "x" << m << " and vector " << m << "x1 read successfully.\n";
    }

    // Broadcast n and m to all
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&m, 1, MPI_INT, 0, MPI_COMM_WORLD);


    if (rank != 0) 
     vec.resize(m);
    
    MPI_Bcast(vec.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int rows_per_proc = n / size;
    int rem = n % size;
    int local_rows = rows_per_proc + (rank < rem ? 1 : 0);

    // Compute counts and displacements
    vector<int> counts(size), displs(size);
    for (int i = 0; i < size; i++) {
        counts[i] = (rows_per_proc + (i < rem ? 1 : 0)) * m;
        displs[i] = (i == 0) ? 0 : displs[i-1] + counts[i-1];
    }

    vector<double> local_mat(local_rows * m);

    MPI_Scatterv(matrix.data(), counts.data(), displs.data(), MPI_DOUBLE, local_mat.data(), local_rows * m, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Perform local matrix-vector multiplication
    vector<double> local_result(local_rows, 0.0);
    for (int i = 0; i < local_rows; i++) {
        for (int j = 0; j < m; j++) {
            local_result[i] += local_mat[i * m + j] * vec[j];
        }
    }

    // Gather results
    vector<int> recv_counts(size), recv_displs(size);
    for (int i = 0; i < size; i++) {
        recv_counts[i] = rows_per_proc + (i < rem ? 1 : 0);
        recv_displs[i] = (i == 0) ? 0 : recv_displs[i-1] + recv_counts[i-1];
    }

    vector<double> final_result;
    if (rank == 0) 
     final_result.resize(n);

    MPI_Gatherv(local_result.data(), local_rows, MPI_DOUBLE, final_result.data(), recv_counts.data(), recv_displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Rank 0 writes result
    if (rank == 0) {
        ofstream outfile("output.txt");
        
        for (int i = 0; i < n; i++)
            outfile << final_result[i] << endl;
        outfile << endl;
        outfile.close();
        cout << "Result written to output.txt\n";
    }

    MPI_Finalize();
    return 0;
}
