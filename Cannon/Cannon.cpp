#include <mpi.h>
#include <iostream>
#include <fstream>
#include <cmath>
#include <vector>
using namespace std;


void printMatrix(const vector<double>& M, int n) {
    for(int i = 0; i < n; i++) {
        for(int j = 0; j < n; j++) {
            cout << M[i*n + j] << " ";
        }
        cout << endl;
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Only square process grids allowed
    int q = (int)sqrt(size);
    if (q * q != size) {
        if (rank == 0)
            cout << "Error: Number of processes must be a perfect square.\n";
        MPI_Finalize();
        return 0;
    }

    int n; // Matrix dimension
    vector<double> A, B;

    // Rank 0 reads input file
    if(rank == 0) {
        ifstream fin("input.txt");
        fin >> n;

        A.resize(n*n);
        B.resize(n*n);

        for(int i = 0; i < n*n; i++) fin >> A[i];
        for(int i = 0; i < n*n; i++) fin >> B[i];

        fin.close();
    }

    // Broadcast dimension 
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Each process receives a sub-block of size (n/q × n/q)
    int block = n / q;

    vector<double> Ablock(block * block);
    vector<double> Bblock(block * block);
    vector<double> Cblock(block * block, 0.0);

    // Scatter blocks
    if(rank == 0) {
        vector<double> tempA(block * block);
        vector<double> tempB(block * block);

        for(int p = 0; p < size; p++) {
            int row = p / q;
            int col = p % q;

            for(int i = 0; i < block; i++)
                for(int j = 0; j < block; j++) {
                    tempA[i*block + j] = A[(row*block + i) * n + (col*block + j)];
                    tempB[i*block + j] = B[(row*block + i) * n + (col*block + j)];
                }

            if(p == 0) {
                Ablock = tempA;
                Bblock = tempB;
            } else {
                MPI_Send(tempA.data(), block*block, MPI_DOUBLE, p, 0, MPI_COMM_WORLD);
                MPI_Send(tempB.data(), block*block, MPI_DOUBLE, p, 1, MPI_COMM_WORLD);
            }
        }
    } 
    else {
        MPI_Recv(Ablock.data(), block*block, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(Bblock.data(), block*block, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }


    int dims[2] = {q, q};
    int periods[2] = {1, 1};
    MPI_Comm Satyam;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &Satyam);

    int coords[2];
    MPI_Cart_coords(Satyam, rank, 2, coords);

    int left, right, up, down;
    MPI_Cart_shift(Satyam, 1, -1, &right, &left);
    MPI_Cart_shift(Satyam, 0, -1, &down, &up);


    MPI_Request reqs[2];

    // SKEW A (left shift by row index)
    for(int s = 0; s < coords[0]; s++) {
    MPI_Isend(Ablock.data(), block*block, MPI_DOUBLE, left, 10, Satyam, &reqs[0]);
    MPI_Irecv(Ablock.data(), block*block, MPI_DOUBLE, right, 10, Satyam, &reqs[1]);
    MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
    }

    // SKEW B (up shift by col index)
    for(int s = 0; s < coords[1]; s++) {
    MPI_Isend(Bblock.data(), block*block, MPI_DOUBLE, up, 20, Satyam, &reqs[0]);
    MPI_Irecv(Bblock.data(), block*block, MPI_DOUBLE, down, 20, Satyam, &reqs[1]);
    MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);  
    }

    // Cannon's main loop
    for(int step = 0; step < q; step++) {

        // Multiply local blocks
        for(int i = 0; i < block; i++)
            for(int k = 0; k < block; k++)
                for(int j = 0; j < block; j++)
                    Cblock[i*block + j] += Ablock[i*block + k] * Bblock[k*block + j];

        // Shift A left
        MPI_Isend(Ablock.data(), block*block, MPI_DOUBLE, left, 2, Satyam, &reqs[0]);
        MPI_Irecv(Ablock.data(), block*block, MPI_DOUBLE, right, 2, Satyam, &reqs[1]);
        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);

        // Shift B up
        MPI_Isend(Bblock.data(), block*block, MPI_DOUBLE, up, 3, Satyam, &reqs[0]);
        MPI_Irecv(Bblock.data(), block*block, MPI_DOUBLE, down, 3, Satyam, &reqs[1]);
        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
    }

    // Gather result blocks to rank 0 
    if(rank == 0) {
        vector<double> C(n*n);
        vector<double> temp(block*block);

        for(int p = 0; p < size; p++) {
            int row = p / q;
            int col = p % q;

            if(p == 0) temp = Cblock;
            else MPI_Recv(temp.data(), block*block, MPI_DOUBLE, p, 4, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            for(int i = 0; i < block; i++)
                for(int j = 0; j < block; j++)
                    C[(row*block + i)*n + (col*block + j)] = temp[i*block + j];
        }

        // output file
        ofstream fout("output.txt");
        for(int i = 0; i < n; i++) {
            for(int j = 0; j < n; j++)
                fout << C[i*n + j] << " ";
            fout << endl;
        }
        fout.close();
        cout << "Output written to output.txt\n";
        
    }
    else {
        MPI_Send(Cblock.data(), block*block, MPI_DOUBLE, 0, 4, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}
